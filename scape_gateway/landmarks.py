"""Exit landmarks: one thing per transition that "the player has arrived" refers to.

A transition's hint is written for the player ("Climb the marble staircase to
the hallway above"). Asked whether such a hint is accomplished, readers split
on what counts: standing at the staircase, or being in the hallway. In the
2026-10-06 confirmation study two independent judges agreed on only 57% of
the frames taken just before a scene change, mostly on hints with an end
state like these.

The scene change is designed to happen when the player reaches the thing they
leave the scene by; the cut replaces going through it. This module names that
thing, the exit landmark, once per transition, and states where the player is
relative to it in terms that can be read off a frame: its share of the
picture's height and the ground left before it. The arrival check and the
study's judges use the same landmark and the same position scale.
"""

from __future__ import annotations

import base64
import json
from typing import Any, Callable, Mapping

# Bump when the wording or the scale changes. A reworded r3 (stricter "not_visible" and
# "passed", whole-structure size) did not raise agreement between the judges on the 167
# development packets (kappa 0.73 against 0.77) and was dropped.
RUBRIC_VERSION = "r2"
POSITIONS = ("not_visible", "far", "approaching", "arrived", "passed")
ARRIVED = frozenset({"arrived", "passed"})
KINDS = ("reach", "appear")

LANDMARK_SYSTEM = "You name things in scene descriptions. Reply with one JSON object and nothing else."
LANDMARK_QUESTION = (
    "A player walks through a first-person scene and leaves it by a transition. The player is shown "
    "this instruction:\n\"{hint}\"\n"
    "The scene: {source}\n"
    "Name the exit landmark: the single place or object in THIS scene that the player walks up to in "
    "order to leave.\n"
    "- It is the thing the player goes through, onto or up: the door, gate, archway, opening, "
    "staircase, ladder, bridge, vehicle door, portal.\n"
    "- It is not something merely passed on the way, and not what lies beyond it. For \"Climb the "
    "marble staircase to the hallway above\" it is \"the marble staircase\". For \"Cross the bridge "
    "toward the market\" it is \"the stone bridge\". For \"Walk past the skeleton to the red curtain\" "
    "it is \"the red curtain\".\n"
    "- Keep the words that tell it apart (colour, material, shape), in a short noun phrase.\n"
    "- If the instruction is to wait or watch for something to appear or happen rather than to go "
    "somewhere, the kind is \"appear\" and the landmark is the thing that appears.\n"
    "Reply as {{\"landmark\": \"...\", \"kind\": \"reach\" or \"appear\"}}"
)

REACH_SCALE = (
    "Image A is where this scene started. Image B is a later moment, seen through the player's eyes.\n"
    "The exit landmark of this scene is: \"{landmark}\".\n"
    "Say where the player is relative to the exit landmark in image B. Go by how much of the "
    "picture's height the landmark takes up in image B and how much walkable ground lies between "
    "the viewer and it:\n"
    "- \"not_visible\": the landmark is not in image B, and the view is not from inside or beyond it.\n"
    "- \"far\": it takes up less than about a quarter of the picture's height, with a long stretch "
    "of ground before it.\n"
    "- \"approaching\": it takes up about a quarter to a half of the picture's height, and several "
    "steps of ground still lie before it.\n"
    "- \"arrived\": the player is at it. It takes up half of the picture's height or more, or runs "
    "off the picture's edges, and at most a step or two of ground remains. For stairs, a ladder, a "
    "bridge or a path this means standing at its first step or plank.\n"
    "- \"passed\": the player is on it, inside it or beyond it: its frame or sides run off the "
    "picture, or the view is from within it.\n"
    "Judge position only. It does not matter whether a door is open or shut, where the player is "
    "looking, what lies beyond the landmark, or what the rest of the scene looks like. If image B is "
    "too collapsed or blurred to find the landmark, answer \"not_visible\". Between two neighbouring "
    "answers, choose by the picture-height rule.\n"
    "Reply as {{\"position\": \"...\", \"reason\": \"<one sentence: share of picture height, ground left>\"}}"
)

APPEAR_SCALE = (
    "Image A is where this scene started. Image B is a later moment, seen through the player's eyes.\n"
    "This scene ends when the following appears: \"{landmark}\".\n"
    "Say whether it is there in image B:\n"
    "- \"arrived\": it is plainly present in image B.\n"
    "- \"not_visible\": it is absent, or only hinted at.\n"
    "Reply as {{\"position\": \"...\", \"reason\": \"<one sentence>\"}}"
)


# The same scale as REACH_SCALE, as the option criteria of a typed Choice question
# for decision models (OpenRouter /api/alpha/decisions).
POSITION_CRITERIA = {
    "not_visible": "The landmark is not in image B, and the view is not from inside or beyond it. "
                   "Also when image B is too collapsed or blurred to find the landmark.",
    "far": "It takes up less than about a quarter of the picture's height, with a long stretch of "
           "ground before it.",
    "approaching": "It takes up about a quarter to a half of the picture's height, and several steps "
                   "of ground still lie before it.",
    "arrived": "The player is at it. It takes up half of the picture's height or more, or runs off the "
               "picture's edges, and at most a step or two of ground remains. For stairs, a ladder, a "
               "bridge or a path this means standing at its first step or plank.",
    "passed": "The player is on it, inside it or beyond it: its frame or sides run off the picture, or "
              "the view is from within it.",
}


def position_instructions(landmark: str, kind: str = "reach") -> str:
    """The instruction of the typed position question for one landmark."""

    if kind == "appear":
        return f'This scene ends when the following appears: "{landmark}". Is it there in image B?'
    return (f'The exit landmark of this scene is: "{landmark}". Where is the player relative to it in '
            "image B? Go by how much of the picture's height the landmark takes up in image B and how "
            "much walkable ground lies between the viewer and it. Judge position only: it does not "
            "matter whether a door is open or shut, where the player is looking, or what lies beyond "
            "the landmark.")


def decision_request(model_id: str, landmark: str, kind: str, start_jpeg: bytes,
                     latest_jpeg: bytes) -> dict[str, Any]:
    """An OpenRouter /api/alpha/decisions request: the position scale as one Choice question."""

    def image(data: bytes) -> dict[str, Any]:
        return {"type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(data).decode()}}

    criteria = POSITION_CRITERIA if kind != "appear" else {
        "arrived": "It is plainly present in image B.", "not_visible": "It is absent, or only hinted at."}
    return {"model": model_id,
            "state": [{"type": "text", "text": "Image A, where this scene started:"}, image(start_jpeg),
                      {"type": "text", "text": "Image B, a later moment seen through the player's eyes:"},
                      image(latest_jpeg)],
            "questions": {"position": {"type": "choice", "instructions": position_instructions(landmark, kind),
                                       "criteria": criteria}}}


HEADING_UNCLEAR = "unclear"


def heading_request(model_id: str, landmarks: list[str], start_jpeg: bytes, latest_jpeg: bytes) -> dict[str, Any]:
    """A decisions request for a fork: which of the scene's exits is the player heading for.

    The position scale reads one landmark at a time, and an exit the player
    has turned away from, cut off by the picture's edge, reads as "runs off
    the picture's edges" (fork pilot, 2026-10-11). This question names all
    exits at once and asks which one lies ahead.
    """

    def image(data: bytes) -> dict[str, Any]:
        return {"type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(data).decode()}}

    names = "; ".join(f'exit_{index + 1} is "{landmark}"' for index, landmark in enumerate(landmarks))
    criteria = {f"exit_{index + 1}": (f'"{landmark}" lies ahead of the player in image B: it is nearer the centre of '
                                      "the picture than any other exit, and the player has turned or moved toward it "
                                      "since image A.")
                for index, landmark in enumerate(landmarks)}
    criteria[HEADING_UNCLEAR] = ("No exit is clearly the one ahead: two exits are about equally near the centre of "
                                 "image B, the view has not changed since image A, or no exit is in view.")
    return {"model": model_id,
            "state": [{"type": "text", "text": "Image A, where this scene started:"}, image(start_jpeg),
                      {"type": "text", "text": "Image B, a later moment seen through the player's eyes:"},
                      image(latest_jpeg)],
            "questions": {"heading": {"type": "choice", "criteria": criteria, "instructions": (
                f"This scene has {len(landmarks)} exits: {names}. Which exit is the player heading for in image B? "
                "Go by which exit lies straight ahead of the player in image B, not by which is larger or nearer. "
                "An exit at the side of the picture, or cut off by its edge, is not the one ahead.")}}}


def parse_heading(reply: Mapping[str, Any], exits: int) -> dict[str, Any]:
    """{"exit": index or None, "p": probability of the top choice} from a heading reply."""

    try:
        answer = reply["answers"]["heading"]
        choice = str(answer["choice"])
        probabilities = {str(k): float(v) for k, v in (answer.get("probabilities") or {}).items()}
    except (KeyError, TypeError, ValueError):
        return {"exit": None, "choice": "unreadable", "p": 0.0}
    index = int(choice[5:]) - 1 if choice.startswith("exit_") and choice[5:].isdigit() else None
    if index is not None and not 0 <= index < exits:
        index = None
    return {"exit": index, "choice": choice, "p": round(probabilities.get(choice, 0.0), 3)}


def parse_decision(reply: Mapping[str, Any]) -> dict[str, Any]:
    """{"position", "arrived", "p_arrived", "reason"} from a decisions reply."""

    try:
        answer = reply["answers"]["position"]
        position = str(answer["choice"])
        probabilities = {str(k): float(v) for k, v in (answer.get("probabilities") or {}).items()}
    except (KeyError, TypeError, ValueError):
        return {"position": "unreadable", "arrived": False, "reason": str(reply)[:200]}
    if position not in POSITIONS:
        return {"position": "unreadable", "arrived": False, "reason": str(reply)[:200]}
    p_arrived = round(sum(probabilities.get(name, 0.0) for name in ARRIVED), 3)
    return {"position": position, "arrived": position in ARRIVED, "p_arrived": p_arrived,
            "reason": f"p(arrived or passed)={p_arrived}"}


def scale_question(landmark: str, kind: str = "reach") -> str:
    """The position question for one landmark, as the observer and the judges are asked it."""

    return (APPEAR_SCALE if kind == "appear" else REACH_SCALE).format(landmark=landmark)


def parse_position(text: str) -> dict[str, Any]:
    """{"position", "arrived", "reason"}; anything unreadable counts as not arrived."""

    try:
        answer = json.loads(text[text.index("{"): text.rindex("}") + 1])
        position = str(answer["position"]).strip().lower()
    except (ValueError, KeyError, TypeError):
        return {"position": "unreadable", "arrived": False, "reason": text[:200]}
    if position not in POSITIONS:
        return {"position": "unreadable", "arrived": False, "reason": text[:200]}
    return {"position": position, "arrived": position in ARRIVED,
            "reason": str(answer.get("reason", ""))[:300]}


def landmark_request(model_id: str, hint: str, source: str) -> dict[str, Any]:
    """A Bedrock Converse request that names a transition's exit landmark."""

    return {
        "modelId": model_id,
        "system": [{"text": LANDMARK_SYSTEM}],
        "messages": [{"role": "user", "content": [
            {"text": LANDMARK_QUESTION.format(hint=hint, source=source[:600])}]}],
        "inferenceConfig": {"temperature": 0.0, "maxTokens": 120},
    }


def parse_landmark(text: str) -> dict[str, str] | None:
    try:
        answer = json.loads(text[text.index("{"): text.rindex("}") + 1])
        landmark = str(answer["landmark"]).strip()
        kind = str(answer.get("kind", "reach")).strip().lower()
    except (ValueError, KeyError, TypeError):
        return None
    if not landmark or kind not in KINDS:
        return None
    return {"landmark": landmark[:120], "kind": kind}


def author_landmarks(export: dict[str, Any], converse: Callable[..., Mapping[str, Any]],
                     model_id: str) -> int:
    """Write "landmark" and "landmark_kind" into every transition trigger that lacks them.

    Returns how many were written. A trigger whose landmark cannot be named is
    left without one; the arrival check then holds that edge's commits back.
    """

    written = 0
    for scene in export["graph"]["scenes"].values():
        for trigger in scene.get("transition_triggers") or []:
            if trigger.get("landmark") or not trigger.get("condition"):
                continue
            source = f"{scene.get('summary', '')}. {scene.get('world_prompt', '')}"
            response = converse(**landmark_request(model_id, trigger["condition"], source))
            named = parse_landmark(response["output"]["message"]["content"][0]["text"])
            if named is not None:
                trigger["landmark"], trigger["landmark_kind"] = named["landmark"], named["kind"]
                written += 1
    return written


def landmarks_of(export: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """edge id -> {"landmark", "kind"} for the triggers that carry one."""

    found: dict[str, dict[str, str]] = {}
    scenes = (export.get("graph") or {}).get("scenes") or {}
    for scene_id, scene in scenes.items():
        for index, trigger in enumerate(scene.get("transition_triggers") or []):
            if isinstance(trigger, Mapping) and trigger.get("landmark"):
                found[str(trigger.get("id") or f"{scene_id}-{index}")] = {
                    "landmark": str(trigger["landmark"]),
                    "kind": str(trigger.get("landmark_kind") or "reach"),
                }
    return found
