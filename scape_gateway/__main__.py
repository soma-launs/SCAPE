"""Run the SCAPE gateway.

    # Local development against a running wasd_server (no GPU provisioning)
    SCAPE_GATEWAY_TOKENS=dev:$(openssl rand -hex 16) \\
        python -m scape_gateway --backend static --upstream http://127.0.0.1:8090

    # Deployment: one pod per session on a RunPod network volume, world bundles
    # in S3, Qwen through Bedrock, secrets from SSM Parameter Store.
    python -m scape_gateway --backend runpod \\
        --public-url https://gateway.example.com \\
        --region EUR-IS-3=<network-volume-id> \\
        --bundle-store s3://<bucket>/scape-gateway \\
        --ssm-prefix /scape-gateway --qwen

Secrets come from the environment (RUNPOD_API_KEY, SCAPE_GATEWAY_TOKENS,
SCAPE_SIGNUP_CODE) or, with --ssm-prefix, from SecureString parameters
`<prefix>/runpod-api-key`, `<prefix>/tokens` and `<prefix>/signup-code`.
See docs/GATEWAY.md.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from aiohttp import web

from .accounts import Accounts
from .authoring import AuthoringService, GRAPH_MODEL, IMAGE_MODEL, OpenRouterImages
from .music import MODEL as MUSIC_MODEL, OpenRouterMusic
from .app import GatewayConfig, create_app, parse_tokens
from .bundles import LocalBundleStore, S3BundleStore
from .pods import Region, RunPodPodBackend, StaticPodBackend
from .lead_ins import FallbackLeadInAuthor, LeadInService, QwenLeadInAuthor
from .qwen import (OPENROUTER_PREFIX, QWEN_MODEL_ID, QwenRelay, bedrock_director_factory,
                   director_factory)
from .runpod_api import DEFAULT_IMAGE, H100_SXM, PodSpec, RunPodClient
from .sessions import Session, SessionLimits, SessionManager
from .store import SessionStore
from .worlds import DEFAULT_NAVIGATION_FALLBACK_CHUNKS

ENTRYPOINT = "bash /workspace/lingbot/src/scripts/runpod_entrypoint.sh"
log = logging.getLogger("scape_gateway")


def _region(value: str) -> Region:
    dc, sep, volume = value.partition("=")
    if not sep or not dc or not volume:
        raise argparse.ArgumentTypeError("--region must be DATACENTER=NETWORK_VOLUME_ID")
    return Region(dc, volume)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m scape_gateway", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--backend", choices=("static", "runpod"), required=True)
    p.add_argument("--upstream", help="static backend: base URL of a running wasd_server")
    p.add_argument("--region", type=_region, action="append", default=[],
                   help="runpod backend: DATACENTER=NETWORK_VOLUME_ID, tried in order")
    p.add_argument("--public-url",
                   help="https URL pods use to reach /internal/* (required for worlds or --qwen)")
    p.add_argument("--gpu", default=H100_SXM)
    p.add_argument("--image", default=DEFAULT_IMAGE)
    p.add_argument("--server-args", default=os.environ.get("LINGBOT_SERVER_ARGS", ""),
                   help="extra wasd_server flags passed to the pod (whitespace separated)")
    p.add_argument("--db", default="var/gateway.sqlite3",
                   help="SQLite path for sessions, accounts and saved worlds")
    p.add_argument("--signup", choices=("invite", "open", "closed"), default="invite",
                   help="invite: signup needs the invite code (default)")
    p.add_argument("--bundle-store", default="var/bundles",
                   help="s3://bucket/prefix or a local directory for world bundles")
    p.add_argument("--aws-region", default=os.environ.get("AWS_REGION", "ap-northeast-2"))
    p.add_argument("--ssm-prefix", help="read secrets from SSM Parameter Store under this prefix")
    p.add_argument("--qwen", action="store_true", help="serve /internal/qwen via Bedrock")
    p.add_argument("--qwen-region", default="us-east-1")
    p.add_argument("--qwen-model-id", default=QWEN_MODEL_ID)
    p.add_argument("--qwen-max-calls", type=int, default=200)
    p.add_argument("--lead-in-model", default="openrouter:meta/muse-spark-1.3-contributor",
                   help="authors each world's lead-in cues: openrouter:<model> (falls back to "
                        "Bedrock --qwen-model-id, then templates) or a Bedrock model id")
    p.add_argument("--director-option", action="append", default=[],
                   help="extra director a session may choose (director A/B): a Bedrock "
                        "model id or openrouter:<model>; the OpenRouter key comes from "
                        "OPENROUTER_API_KEY or <ssm-prefix>/openrouter-api-key")
    p.add_argument("--image-host", action="append", default=[],
                   help="allowed key-image host (repeatable); default any https host")
    p.add_argument("--sample-world", type=Path, help="export JSON offered on /play")
    p.add_argument("--authoring", action="store_true", help="enable story and image generation for the web creator")
    p.add_argument("--graph-model", default=GRAPH_MODEL, help="OpenRouter model for story graphs")
    p.add_argument("--image-model", default=IMAGE_MODEL, help="OpenRouter model for scene images")
    p.add_argument("--music-model", default=MUSIC_MODEL, help="OpenRouter model for scene music")
    p.add_argument("--navigation-fallback-chunks", type=int,
                   default=DEFAULT_NAVIGATION_FALLBACK_CHUNKS,
                   help="held-forward chunks that stage the first exit's lead-in (0: off)")
    p.add_argument("--max-sessions", type=int, default=2)
    p.add_argument("--slow-host-ms", type=float, default=3000.0,
                   help="replace a pod whose steady warmup chunk is slower than this "
                        "(chunk 3: healthy ~1.6 s, slow hosts ~4.3 s); 0 disables")
    p.add_argument("--ready-timeout", type=float, default=1500.0,
                   help="seconds for model load + compile warmup before failing")
    p.add_argument("--idle-timeout", type=float, default=600.0)
    p.add_argument("--max-session-seconds", type=float, default=3600.0)
    return p


def _load_secrets(args) -> tuple[str | None, str, str | None]:
    runpod_key = os.environ.get("RUNPOD_API_KEY")
    tokens = os.environ.get("SCAPE_GATEWAY_TOKENS", "")
    signup_code = os.environ.get("SCAPE_SIGNUP_CODE")
    if args.ssm_prefix:
        import boto3

        ssm = boto3.client("ssm", region_name=args.aws_region)
        prefix = args.ssm_prefix.rstrip("/")

        def param(name: str, required: bool = True) -> str | None:
            try:
                return ssm.get_parameter(Name=f"{prefix}/{name}", WithDecryption=True)["Parameter"]["Value"]
            except ssm.exceptions.ParameterNotFound:
                if required:
                    raise
                return None

        runpod_key = runpod_key or param("runpod-api-key")
        tokens = tokens or param("tokens")
        if args.signup == "invite":
            signup_code = signup_code or param("signup-code", required=False)
    return runpod_key, tokens, signup_code


def _openrouter_key(args) -> str | None:
    key = os.environ.get("OPENROUTER_API_KEY")
    if key or not args.ssm_prefix:
        return key
    import boto3

    ssm = boto3.client("ssm", region_name=args.aws_region)
    name = f"{args.ssm_prefix.rstrip('/')}/openrouter-api-key"
    return ssm.get_parameter(Name=name, WithDecryption=True)["Parameter"]["Value"].strip()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    logging.getLogger("aiohttp.access").setLevel(logging.WARNING)
    runpod_key, raw_tokens, signup_code = _load_secrets(args)
    tokens = parse_tokens(raw_tokens)
    if args.signup == "invite" and not signup_code:
        print("--signup invite needs SCAPE_SIGNUP_CODE or <ssm-prefix>/signup-code;"
              " signup is closed", file=sys.stderr)
    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    accounts = Accounts(
        args.db,
        signup_code=signup_code if args.signup == "invite" else None,
        signup_open=args.signup == "open",
    )
    public_url = (args.public_url or "").rstrip("/")
    if public_url and not public_url.startswith("https://"):
        print("--public-url must be https (pods send their token to it)", file=sys.stderr)
        return 2

    if args.backend == "static":
        if not args.upstream:
            print("--upstream is required for the static backend", file=sys.stderr)
            return 2
        backend = StaticPodBackend(args.upstream)
        max_sessions = 1  # a single server admits one player
    else:
        if not args.region:
            print("at least one --region is required for the runpod backend", file=sys.stderr)
            return 2
        if not runpod_key:
            print("RUNPOD_API_KEY (or <ssm-prefix>/runpod-api-key) is required", file=sys.stderr)
            return 2
        template = PodSpec(
            name="template",
            data_center_id=args.region[0].data_center_id,
            network_volume_id=args.region[0].network_volume_id,
            gpu_type_id=args.gpu,
            image=args.image,
            ports="8090/http",
            env={"LINGBOT_SERVER_ARGS": args.server_args} if args.server_args else {},
            docker_args=ENTRYPOINT,
            require_public_ip=False,  # traffic uses the HTTPS proxy, not SSH
        )
        backend = RunPodPodBackend(RunPodClient(runpod_key), args.region, template)
        max_sessions = args.max_sessions

    if args.bundle_store.startswith("s3://"):
        bucket, _, prefix = args.bundle_store[5:].partition("/")
        bundles = S3BundleStore(bucket, prefix=prefix or "scape-gateway", region=args.aws_region)
    else:
        bundles = LocalBundleStore(args.bundle_store)

    store = SessionStore(args.db)
    qwen = None
    author = None
    openrouter_key = None
    if args.qwen:
        if not public_url:
            print("--qwen needs --public-url so pods can reach /internal/qwen", file=sys.stderr)
            return 2
        openrouter_key = None
        if (args.lead_in_model.startswith(OPENROUTER_PREFIX)
                or any(o.startswith((OPENROUTER_PREFIX, "arrival:", "choose:")) for o in args.director_option)):
            try:
                openrouter_key = _openrouter_key(args)
            except Exception as exc:  # noqa: BLE001 - Bedrock-only gateway still works
                logging.warning("no OpenRouter key (%s); OpenRouter models disabled", exc)
            if not openrouter_key and args.director_option:
                args.director_option = [o for o in args.director_option
                                        if not o.startswith((OPENROUTER_PREFIX, "arrival:", "choose:"))]
        qwen = QwenRelay(
            bedrock_director_factory(region=args.qwen_region, model_id=args.qwen_model_id),
            model_id=args.qwen_model_id,
            max_calls_per_session=args.qwen_max_calls,
            options={spec: director_factory(spec, region=args.qwen_region,
                                            openrouter_key=openrouter_key)
                     for spec in args.director_option},
        )
        # Muse on OpenRouter writes the best cues (docs/
        # MODEL_EVAL_DIRECTOR_GRAPH_20260926.md); instance-role Bedrock Qwen
        # is the fallback.
        authors = []
        if args.lead_in_model.startswith(OPENROUTER_PREFIX) and openrouter_key:
            from scape_story.openrouter import OpenRouterConverseClient

            model = args.lead_in_model[len(OPENROUTER_PREFIX):]
            authors.append(QwenLeadInAuthor(
                OpenRouterConverseClient(openrouter_key, timeout_seconds=60),
                model_id=model, source=model.split("/")[-1]))
        bedrock_model = (args.qwen_model_id if args.lead_in_model.startswith(OPENROUTER_PREFIX)
                         else args.lead_in_model)
        authors.append(QwenLeadInAuthor.from_boto3(
            region_name=args.qwen_region, model_id=bedrock_model))
        author = FallbackLeadInAuthor(authors)

    def pod_env(session: Session) -> dict[str, str]:
        env: dict[str, str] = {}
        if session.bundle_key:
            if not public_url:
                raise RuntimeError("worlds need --public-url so pods can download them")
            env["LINGBOT_BUNDLE_URL"] = f"{public_url}/internal/pods/bundle"
            env["LINGBOT_POD_TOKEN"] = session.pod_token
        if qwen is not None:
            env["LINGBOT_QWEN_PROXY_URL"] = f"{public_url}/internal/qwen"
            env["LINGBOT_QWEN_PROXY_TOKEN"] = session.pod_token
        return env

    manager = SessionManager(
        backend,
        # Readiness is polled through the RunPod proxy; 2 s bounds the delay
        # between the server listening and the session showing `ready`.
        ready_poll_interval=2.0,
        limits=SessionLimits(
            max_active_sessions=max_sessions,
            ready_timeout=args.ready_timeout,
            idle_timeout=args.idle_timeout,
            max_session_seconds=args.max_session_seconds,
        ),
        store=store,
        bundles=bundles,
        slow_host_ms=args.slow_host_ms or None,
        pod_env=pod_env,
    )
    config = GatewayConfig(
        navigation_fallback_chunks=args.navigation_fallback_chunks,
        image_hosts=frozenset(h.lower() for h in args.image_host),
        sample_world=args.sample_world,
    )
    lead_ins = LeadInService(author, store)
    authoring = None
    if args.authoring:
        from scape_story.graph_generation import BedrockQwenStoryGraphGenerator
        from scape_story.openrouter import OpenRouterConverseClient

        openrouter_key = openrouter_key or _openrouter_key(args)
        if not openrouter_key:
            print("--authoring requires OPENROUTER_API_KEY or SSM openrouter-api-key", file=sys.stderr)
            return 2
        generator = BedrockQwenStoryGraphGenerator(
            OpenRouterConverseClient(openrouter_key, timeout_seconds=180),
            model_id=args.graph_model, minimum_nodes=2, maximum_nodes=6)
        authoring = AuthoringService(args.db, generator, OpenRouterImages(openrouter_key, args.image_model),
                                     lead_ins=lead_ins)
    web.run_app(create_app(manager, tokens, config=config, qwen=qwen, accounts=accounts,
                           lead_ins=lead_ins, authoring=authoring,
                           music=OpenRouterMusic(openrouter_key, args.music_model) if openrouter_key else None),
                host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
