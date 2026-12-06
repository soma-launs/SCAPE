"""OpenRouter behind the Bedrock Converse interface.

The director (BedrockQwenDirector), the story graph generator and the
gateway's lead-in author all talk to a client with a Bedrock-style
``converse(**request)``. ``OpenRouterConverseClient`` accepts the same
request, sends it to OpenRouter's OpenAI-compatible chat completions API and
returns a Converse-shaped response, so any OpenRouter model can take their
place without touching their prompts, schemas or parsing:

- ``system`` text becomes the system message; user text and images (as
  base64 data URLs) keep their order;
- ``inferenceConfig`` maxTokens/temperature map to max_tokens/temperature;
- an ``outputConfig`` JSON schema becomes ``response_format`` json_schema,
  and providers that cannot honour it are skipped (``require_parameters``);
- the answer text, token usage and stop reason come back where Converse
  puts them. Reasoning text, if any, is not returned as content.

The API key is passed in by the caller (the gateway reads it from SSM); it is
never logged.
"""

from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
from typing import Any, Mapping

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
_MIME = {"jpeg": "image/jpeg", "jpg": "image/jpeg", "png": "image/png",
         "webp": "image/webp", "gif": "image/gif"}


class OpenRouterError(RuntimeError):
    """An OpenRouter request that failed; the message never contains the key."""


def _content(blocks: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for block in blocks:
        if "text" in block:
            parts.append({"type": "text", "text": block["text"]})
        elif "image" in block:
            image = block["image"]
            mime = _MIME.get(str(image.get("format", "jpeg")).lower(), "image/jpeg")
            data = base64.b64encode(image["source"]["bytes"]).decode("ascii")
            parts.append({"type": "image_url",
                          "image_url": {"url": f"data:{mime};base64,{data}"}})
        else:
            raise ValueError(f"unsupported Converse content block: {sorted(block)}")
    return parts


def chat_request(request: Mapping[str, Any], *, reasoning: Mapping[str, Any] | None = None,
                 min_max_tokens: int = 0) -> dict[str, Any]:
    """The OpenRouter chat completions body for a Bedrock Converse request.

    Reasoning models spend max_tokens on thinking before the answer, so a
    tight cap can end with no answer at all. ``reasoning``
    (e.g. {"effort": "low"}) and ``min_max_tokens`` adapt such models
    without changing the callers' requests.
    """

    messages: list[dict[str, Any]] = []
    system = "\n\n".join(item["text"] for item in request.get("system") or [] if "text" in item)
    if system:
        messages.append({"role": "system", "content": system})
    for message in request["messages"]:
        messages.append({"role": message["role"], "content": _content(message["content"])})
    body: dict[str, Any] = {"model": request["modelId"], "messages": messages}
    config = request.get("inferenceConfig") or {}
    if "maxTokens" in config:
        body["max_tokens"] = max(int(config["maxTokens"]), min_max_tokens)
    if reasoning:
        body["reasoning"] = dict(reasoning)
    if "temperature" in config:
        body["temperature"] = config["temperature"]
    text_format = ((request.get("outputConfig") or {}).get("textFormat") or {})
    if text_format.get("type") == "json_schema":
        schema = text_format["structure"]["jsonSchema"]
        body["response_format"] = {"type": "json_schema", "json_schema": {
            "name": schema.get("name", "response"),
            "schema": json.loads(schema["schema"]),
        }}
        body["provider"] = {"require_parameters": True}
    return body


def converse_response(raw: Mapping[str, Any]) -> dict[str, Any]:
    """A Converse-shaped response for an OpenRouter chat completion."""

    if raw.get("error"):
        raise OpenRouterError(f"OpenRouter error: {json.dumps(raw['error'])[:500]}")
    choice = (raw.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    text = message.get("content")
    if isinstance(text, list):  # some providers return content parts
        text = "".join(part.get("text", "") for part in text if isinstance(part, Mapping))
    usage = raw.get("usage") or {}
    return {
        "output": {"message": {"role": "assistant",
                               "content": [{"text": text or ""}]}},
        "stopReason": choice.get("finish_reason"),
        "usage": {
            "inputTokens": usage.get("prompt_tokens", 0),
            "outputTokens": usage.get("completion_tokens", 0),
            "totalTokens": usage.get("total_tokens", 0),
            "cost": usage.get("cost"),
        },
        "ResponseMetadata": {"RequestId": raw.get("id")},
        "provider": raw.get("provider"),
    }


class OpenRouterConverseClient:
    """``converse(**request)`` over OpenRouter (see module docstring)."""

    def __init__(self, api_key: str, *, timeout_seconds: float = 60.0,
                 url: str = OPENROUTER_URL, app_title: str = "SCAPE",
                 reasoning: Mapping[str, Any] | None = None,
                 min_max_tokens: int = 0) -> None:
        if not api_key:
            raise ValueError("an OpenRouter API key is required")
        self._api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.url = url
        self.app_title = app_title
        self.reasoning = dict(reasoning) if reasoning else None
        self.min_max_tokens = min_max_tokens

    def __repr__(self) -> str:  # never show the key
        return f"OpenRouterConverseClient(url={self.url!r})"

    def converse(self, **request: Any) -> dict[str, Any]:
        body = chat_request(request, reasoning=self.reasoning, min_max_tokens=self.min_max_tokens)
        try:
            return self._post(body)
        except OpenRouterError as exc:
            # Non-reasoning models have no endpoint that accepts "reasoning"
            # when parameters are required (HTTP 404); ask without it.
            if "reasoning" not in body or "No endpoints found" not in str(exc):
                raise
        body.pop("reasoning")
        return self._post(body)

    def _post(self, body: Mapping[str, Any]) -> dict[str, Any]:
        http = urllib.request.Request(self.url, data=json.dumps(body).encode("utf-8"),
                                      method="POST", headers={
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "X-Title": self.app_title,
        })
        try:
            with urllib.request.urlopen(http, timeout=self.timeout_seconds) as response:
                raw = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            raise OpenRouterError(f"OpenRouter HTTP {exc.code}: {detail}") from None
        except urllib.error.URLError as exc:
            raise OpenRouterError(f"OpenRouter unreachable: {exc.reason}") from None
        return converse_response(raw)


def openrouter_key_from_ssm(name: str = "/scape-gateway/openrouter-api-key", *,
                            region: str = "ap-northeast-2", profile: str | None = None) -> str:
    """The OpenRouter key from an SSM SecureString (instance role or named profile)."""

    import boto3

    session = boto3.Session(profile_name=profile) if profile else boto3.Session()
    ssm = session.client("ssm", region_name=region)
    return ssm.get_parameter(Name=name, WithDecryption=True)["Parameter"]["Value"].strip()
