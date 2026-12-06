"""A second look before a scene change: has the player arrived?

The director decides from recent frames together with the edge's cue prompts
and the target's description, and in the 2026-10-06 transition study it called
a landmark "close ahead" at 0.92 confidence while it was still at the far end
of the hall, often quoting the cue prompt as its evidence (21 of its 32
commits were judged premature). This check asks one narrower question with
less to lean on: the scene's first frame, the newest frame, and the edge's exit
landmark, on the position scale of `landmarks.py`. No cue prompts, no target
description, no input log.

History of the check: a1 asked for "almost no floor left" and held commits
30-50 s after the player stood at the door. a2 loosened that and cut at the
first frame it called arrived, which a stricter reader often still called
approaching (confirmation study, 2026-10-07). a3 asks about a named landmark on
a scale tied to its share of the picture's height, and wants two looks in a
row to agree before the cut. a4 adds the fork: in a scene with several
outgoing edges the director staged its first-listed edge whichever way the
player had turned (fork pilot, 2026-10-11), and that edge's cues then pulled
the picture to the wrong exit. The gate now chooses the edge to stage. With a
decision model it asks one question naming every exit landmark: which one is
the player heading for. On 114 pilot frames taken before any cue, that answer
matched the player's turn in 87 and was "unclear" in 27, never the other
exit; reading the position scale per landmark and taking the nearest gave 48
matches and 8 wrong exits, mostly an exit cut off by the picture's edge read
as "arrived". The scale rule remains for checkers without the question.
"""

from __future__ import annotations

import asyncio
import dataclasses
import time
import uuid
from typing import Any, Callable, Mapping

from scape_story import EventProposal, ProposalIntent

from .landmarks import (POSITIONS, decision_request, heading_request, landmark_request, parse_decision,
                        parse_heading, parse_landmark, parse_position, scale_question)

DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"


def decision_checker(api_key: str, model_id: str, *, timeout_seconds: float = 15.0,
                     threshold: float | None = None,
                     post: Callable[..., Mapping[str, Any]] | None = None) -> Callable[..., dict[str, Any]]:
    """An arrival check answered by a decision model (typed Choice with probabilities).

    On the 167 commit packets of the first two studies Perplexity Decider 27B
    passed 73, of which the three judges' majority called 69 arrived, in 1.0 s
    a call; the generative Qwen3-VL check passed 93 with 76 arrived in about 5 s.

    Without `threshold` a look counts as arrived when the model's top choice is
    "arrived" or "passed". With it, when the probability of those two options
    together reaches the threshold: on the same packets (Decider V1.1) 0.35
    passes 87 with 79 arrived and misses 10 arrivals, where the top choice
    passes 70 with 66 and misses 23.
    """

    def default_post(body: Mapping[str, Any]) -> Mapping[str, Any]:
        import json
        import urllib.request

        request = urllib.request.Request(DECISIONS_URL, data=json.dumps(body).encode(), headers={
            "Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            return json.loads(response.read())

    send = post or default_post

    def check(mark: Mapping[str, str], start_jpeg: bytes, latest_jpeg: bytes) -> dict[str, Any]:
        reply = send(decision_request(model_id, mark["landmark"], mark["kind"], start_jpeg, latest_jpeg))
        verdict = {**parse_decision(reply), "check_model": reply.get("model") or model_id}
        if threshold is not None and "p_arrived" in verdict:
            verdict["arrived"], verdict["threshold"] = verdict["p_arrived"] >= threshold, threshold
        return verdict

    def heading(landmarks: list[str], start_jpeg: bytes, latest_jpeg: bytes) -> dict[str, Any]:
        """Which of a fork's exit landmarks the player is heading for: {"exit": index or None}."""
        return parse_heading(send(heading_request(model_id, landmarks, start_jpeg, latest_jpeg)), len(landmarks))

    check.heading = heading  # type: ignore[attr-defined]
    return check

ARRIVAL_VERSION = "a4"
# Looks in a row that must say "arrived" or "passed" before a commit goes through.
REQUIRED_LOOKS = 2
# The position scale as an order: not visible < far < approaching < arrived < passed.
RANK = {name: index for index, name in enumerate(POSITIONS)}

SYSTEM = (
    "You compare two frames from a first-person interactive video and report where the player "
    "stands relative to a landmark. Judge only from the images. Reply with one JSON object."
)


def arrival_request(model_id: str, question: str, start_jpeg: bytes, latest_jpeg: bytes) -> dict[str, Any]:
    """A Bedrock Converse request for the arrival check."""

    def image(data: bytes) -> dict[str, Any]:
        return {"image": {"format": "jpeg", "source": {"bytes": data}}}

    return {
        "modelId": model_id,
        "system": [{"text": SYSTEM}],
        "messages": [{"role": "user", "content": [
            {"text": question},
            {"text": "Image A:"}, image(start_jpeg),
            {"text": "Image B:"}, image(latest_jpeg),
        ]}],
        "inferenceConfig": {"temperature": 0.0, "maxTokens": 300},
    }


CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"


def llm_checker(api_key: str, model_id: str, *, timeout_seconds: float = 25.0,
                post: Callable[..., Mapping[str, Any]] | None = None) -> Callable[..., dict[str, Any]]:
    """An arrival check answered by a generative model on OpenRouter.

    The model gets the position scale as text, as the study's judges do. On
    the 167 commit packets of the first two studies Gemini 3.8 Flash agreed
    with the judges on 94% (97% of what it passed had arrived, 92% of
    arrivals passed) at 3.7 s a call.
    """

    def default_post(body: Mapping[str, Any]) -> Mapping[str, Any]:
        import json
        import urllib.request

        request = urllib.request.Request(CHAT_URL, data=json.dumps(body).encode(), headers={
            "Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            return json.loads(response.read())

    send = post or default_post

    def check(mark: Mapping[str, str], start_jpeg: bytes, latest_jpeg: bytes) -> dict[str, Any]:
        import base64

        def image(data: bytes) -> dict[str, Any]:
            return {"type": "image_url",
                    "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(data).decode()}}

        reply = send({
            "model": model_id, "temperature": 0, "max_tokens": 1500, "reasoning": {"effort": "low"},
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": [
                {"type": "text", "text": scale_question(mark["landmark"], mark["kind"])},
                {"type": "text", "text": "Image A:"}, image(start_jpeg),
                {"type": "text", "text": "Image B:"}, image(latest_jpeg)]}],
        })
        text = reply["choices"][0]["message"]["content"] or ""
        return {**parse_position(text), "check_model": reply.get("model") or model_id}

    return check


class ArrivalGate:
    """A director whose commits must also pass the arrival check.

    Wraps another director. Staging and "no event" pass through. A commit goes
    through only after the check has answered "arrived" or "passed" for the
    edge's exit landmark on REQUIRED_LOOKS consecutive calls; until then the
    call is reported as no event and the scene goes on. A commit the check
    cannot run on (no landmark, a failed call) is held back as well.

    Once the director has asked to commit an edge and been held back, later
    calls in that scene run only the check: the director has said what it
    will say, and one model call instead of two halves the time between looks.

    In a scene with more than one outgoing edge the director's request to
    stage says only that it is time for cues, not for which edge. The gate
    asks the checker which exit landmark the player is heading for and stages
    that edge; while the answer is "unclear" nothing is staged and the scene
    goes on. A checker without that question falls back to the position
    scale: the edge whose landmark is nearest, if exactly one is.

    `hints` maps an edge id to {"hint", "landmark", "kind"}. An edge without a
    landmark gets one named from its hint the first time it is needed.
    """

    def __init__(self, base: Any, converse: Callable[..., Mapping[str, Any]], *, model_id: str,
                 audit_sink: Callable[[Mapping[str, Any]], None] | None = None,
                 on_call: Callable[[], None] | None = None, required_looks: int = REQUIRED_LOOKS,
                 checker: Callable[..., dict[str, Any]] | None = None, check_commits: bool = True):
        self.base = base
        # False: choose the edge at a fork but let the director's commits through unchecked
        # (study control for separating the choice of edge from the condition check).
        self.check_commits = check_commits
        self.converse = converse
        self.model_id = model_id
        self.audit_sink = audit_sink
        self.on_call = on_call
        self.required_looks = required_looks
        # None: ask `model_id` through `converse`. Otherwise a callable
        # (mark, start_jpeg, latest_jpeg) -> verdict, such as decision_checker().
        self.checker = checker
        self.hints: Mapping[str, Mapping[str, str]] = {}
        self.last_call: Any = None
        self._named: dict[str, dict[str, str] | None] = {}
        self._scene: str | None = None
        self._scene_start: bytes | None = None
        self._held: tuple[EventProposal, Any] | None = None  # the director's commit and its call
        self._looks = 0

    async def propose(self, context: Any) -> EventProposal | None:
        if self.on_call is not None:
            self.on_call()
        frames = sorted(context.keyframes, key=lambda frame: frame.chunk_id)
        if context.current_node_id != self._scene:
            self._scene, self._scene_start, self._held, self._looks = context.current_node_id, None, None, 0
        if self._scene_start is None and frames:
            self._scene_start = frames[0].image_bytes
        lead_in = getattr(context, "active_lead_in_edge_id", None)
        if self._held is not None and lead_in not in (None, self._held[0].edge_id):
            self._held, self._looks = None, 0
        began = time.monotonic()
        if self._held is None:
            proposal = await self.base.propose(context)
            call = self.base.last_call
            self.last_call = call
            if proposal is None or proposal.intent != ProposalIntent.COMMIT:
                if (proposal is not None and proposal.intent == ProposalIntent.STAGE
                        and len(getattr(context, "allowed_edges", None) or ()) > 1):
                    return await self._stage_at_fork(context, proposal, call, frames, began)
                return proposal
            if not self.check_commits:
                return proposal
        else:
            request_id = f"qwen-{uuid.uuid4().hex}"
            proposal = dataclasses.replace(self._held[0], request_id=request_id,
                                           based_on_chunk=context.chunk_id)
            call = dataclasses.replace(self._held[1], request_id=request_id,
                                       based_on_chunk=context.chunk_id, bedrock_request_id=None, usage={})
        verdict = await self._check(proposal, frames)
        self._looks = self._looks + 1 if verdict.get("arrived") else 0
        verdict["looks"] = self._looks
        note = (f"arrival check {self._looks}/{self.required_looks}: {verdict.get('position')}: "
                f"{verdict.get('reason', '')}")[:300]
        if self.audit_sink is not None:
            self.audit_sink({"request_id": proposal.request_id, "arrival_check": verdict,
                             "check_only": self._held is not None,
                             "director_decision": call.decision, "director_evidence": list(call.evidence)})
        latency = int((time.monotonic() - began) * 1000)
        if self._looks >= self.required_looks:
            self._held, self._looks = None, 0
            self.last_call = dataclasses.replace(call, decision="commit_edge", latency_ms=latency,
                                                 evidence=(*proposal.evidence, note))
            return dataclasses.replace(proposal, evidence=(*proposal.evidence, note))
        if self._held is None:
            self._held = (proposal, call)
        self.last_call = dataclasses.replace(call, decision="no_event", edge_id=None, observations=(),
                                             latency_ms=latency, evidence=(note,))
        return None

    async def _landmark(self, edge_id: str) -> dict[str, str] | None:
        entry = self.hints.get(edge_id) or {}
        if entry.get("landmark"):
            return {"landmark": entry["landmark"], "kind": entry.get("kind") or "reach"}
        if edge_id not in self._named:
            named = None
            if entry.get("hint"):
                try:
                    request = landmark_request(self.model_id, entry["hint"], entry.get("source", ""))
                    response = await asyncio.to_thread(lambda: self.converse(**request))
                    named = parse_landmark(response["output"]["message"]["content"][0]["text"])
                except Exception:  # noqa: BLE001 - no landmark holds the edge's commits back
                    named = None
            self._named[edge_id] = named
        return self._named[edge_id]

    async def _stage_at_fork(self, context: Any, proposal: EventProposal, call: Any,
                             frames: list[Any], began: float) -> EventProposal | None:
        edges = [edge for edge in context.allowed_edges if edge.lead_in_prompts]
        heading = getattr(self.checker, "heading", None)
        marks = [await self._landmark(edge.id) for edge in edges]
        if heading is not None and all(marks) and self._scene_start is not None and frames:
            names = [mark["landmark"] for mark in marks]
            try:
                seen = await asyncio.to_thread(lambda: heading(names, self._scene_start, frames[-1].image_bytes))
            except Exception as exc:  # noqa: BLE001 - a failed look stages nothing
                seen = {"exit": None, "choice": f"error: {type(exc).__name__}"}
            choice = edges[seen["exit"]] if seen.get("exit") is not None else None
            read: dict[str, Any] = {"rule": "heading", "choice": seen.get("choice"), "p": seen.get("p")}
        else:
            looks = await asyncio.gather(*(self._position(edge.id, frames) for edge in edges))
            ranks = [RANK.get(str(look.get("position")), -1) for look in looks]
            nearest = max(ranks, default=-1)
            leaders = [edge for edge, rank in zip(edges, ranks) if rank == nearest]
            choice = leaders[0] if nearest >= RANK["far"] and len(leaders) == 1 else None
            read = {"rule": "scale", "positions": {edge.id: look.get("position") for edge, look in zip(edges, looks)}}
        note = (f"fork {read}: " + (f"staging {choice.id}" if choice is not None
                                    else "no exit is clearly ahead, waiting"))[:300]
        if self.audit_sink is not None:
            self.audit_sink({"request_id": proposal.request_id, "fork_choice": {
                "version": ARRIVAL_VERSION, **read, "director_edge": proposal.edge_id,
                "staged_edge": choice.id if choice is not None else None}})
        latency = int((time.monotonic() - began) * 1000)
        if choice is None:
            self.last_call = dataclasses.replace(call, decision="no_event", edge_id=None, observations=(),
                                                 latency_ms=latency, evidence=(note,))
            return None
        self.last_call = dataclasses.replace(call, edge_id=choice.id, latency_ms=latency,
                                             evidence=(*call.evidence, note))
        return dataclasses.replace(proposal, edge_id=choice.id, event_id=choice.event_id,
                                   evidence=(*proposal.evidence, note))

    async def _position(self, edge_id: str, frames: list[Any]) -> dict[str, Any]:
        mark = await self._landmark(edge_id)
        if mark is None or self._scene_start is None or not frames:
            return {"position": "unchecked", "arrived": False}
        try:
            return await self._look(mark, self._scene_start, frames[-1].image_bytes)
        except Exception as exc:  # noqa: BLE001 - an edge whose look failed is not staged
            return {"position": "error", "arrived": False, "reason": f"{type(exc).__name__}: {exc}"[:200]}

    async def _look(self, mark: Mapping[str, str], start: bytes, latest: bytes) -> dict[str, Any]:
        if self.checker is not None:
            return await asyncio.to_thread(lambda: self.checker(mark, start, latest))
        request = arrival_request(self.model_id, scale_question(mark["landmark"], mark["kind"]), start, latest)
        response = await asyncio.to_thread(lambda: self.converse(**request))
        return parse_position(response["output"]["message"]["content"][0]["text"])

    async def _check(self, proposal: EventProposal, frames: list[Any]) -> dict[str, Any]:
        mark = await self._landmark(proposal.edge_id or "")
        if mark is None or self._scene_start is None or not frames:
            return {"position": "unchecked", "arrived": False, "reason": "no landmark or frames for this edge"}
        start, latest = self._scene_start, frames[-1].image_bytes
        began = time.monotonic()
        try:
            verdict = await self._look(mark, start, latest)
        except Exception as exc:  # noqa: BLE001 - a failed check holds the commit back
            verdict = {"position": "error", "arrived": False, "reason": f"{type(exc).__name__}: {exc}"[:200]}
        return {**verdict, "version": ARRIVAL_VERSION, "landmark": mark["landmark"],
                "latency_ms": int((time.monotonic() - began) * 1000)}
