"""Generate short instrumental scene music through OpenRouter."""
from __future__ import annotations

import base64
import binascii
import json
import urllib.request

MODEL = "google/lyria-3-clip-preview"
MAX_AUDIO_BYTES = 8 * 1024 * 1024


def decode_mp3(value: str) -> bytes:
    if not isinstance(value, str):
        raise ValueError("Music must be an MP3 file.")
    if value.startswith(("data:audio/mpeg;base64,", "data:audio/mp3;base64,")):
        value = value.partition(",")[2]
    try:
        data = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("Music must be a valid MP3 file.") from None
    if not 0 < len(data) <= MAX_AUDIO_BYTES or not (data.startswith(b"ID3") or data[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")):
        raise ValueError("Choose an MP3 file smaller than 8 MB.")
    return data


def _audio_data(message: dict) -> str | None:
    audio = message.get("audio")
    if isinstance(audio, dict) and isinstance(audio.get("data"), str):
        return audio["data"]
    content = message.get("content")
    if isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue
            audio = part.get("audio") or part.get("output_audio")
            if isinstance(audio, dict) and isinstance(audio.get("data"), str):
                return audio["data"]
            if part.get("type") in ("audio", "output_audio") and isinstance(part.get("data"), str):
                return part["data"]
    return None


class OpenRouterMusic:
    def __init__(self, key: str, model: str = MODEL):
        self._key, self.model = key, model

    def generate(self, prompt: str) -> bytes:
        body = {"model": self.model, "modalities": ["text", "audio"], "stream": True,
                "messages": [{"role": "user", "content": (
                    "Create a 30-second seamless-feeling instrumental background music clip for an interactive world. "
                    "No singing, speech, or sound effects. Keep a steady level and leave room for game sounds. "
                    + prompt)}]}
        request = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json", "X-Title": "SCAPE"},
            method="POST")
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                chunks = []
                size = 0
                for line in response:
                    if not line.startswith(b"data: "):
                        continue
                    event = line[6:].strip()
                    if event == b"[DONE]":
                        break
                    raw = json.loads(event)
                    if raw.get("error"):
                        raise ValueError("provider stream failed")
                    data = _audio_data(raw.get("choices", [{}])[0].get("delta", {}))
                    if not data:
                        continue
                    if data.startswith(("data:audio/mpeg;base64,", "data:audio/mp3;base64,")):
                        data = data.partition(",")[2]
                    chunk = base64.b64decode(data, validate=True)
                    size += len(chunk)
                    if size > MAX_AUDIO_BYTES:
                        raise ValueError("provider audio is too large")
                    chunks.append(chunk)
            if not chunks:
                raise ValueError("Music provider returned no audio")
            return decode_mp3(base64.b64encode(b"".join(chunks)).decode())
        except Exception:
            # Provider errors may include account data; never echo them to users or logs.
            raise RuntimeError("Music generation failed. Try again or upload an MP3.") from None
