"""Opt-in single-director control with explicit landmark and heading criteria.

The director makes one ordinary Bedrock call per observation. It gets the
scene-start and latest frames, the existing context/cues, and SCAPE's landmark
criteria. Its proposal is returned directly: no ArrivalGate, second model,
probability threshold, or consecutive-look rule is applied here.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Mapping

from scape_story import DirectorContext, DirectorFrame, EventProposal
from scape_story.providers import BedrockQwenDirector

from .landmarks import POSITION_CRITERIA, heading_request, position_instructions


class LandmarkDirector(BedrockQwenDirector):
    """Study comparator; the default director is unchanged."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.hints: Mapping[str, Mapping[str, str]] = {}
        self._scene: str | None = None
        self._scene_start: DirectorFrame | None = None

    async def propose(self, context: DirectorContext) -> EventProposal | None:
        if context.current_node_id != self._scene:
            self._scene, self._scene_start = context.current_node_id, None
        frames = sorted(context.keyframes, key=lambda frame: frame.chunk_id)
        if frames:
            if self._scene_start is None:
                self._scene_start = frames[0]
            context = dataclasses.replace(context, keyframes=(self._scene_start, frames[-1]))
        return await super().propose(context)

    @staticmethod
    def _system_prompt() -> str:
        return (
            "You are the transition director for a first-person interactive world. "
            "Image A is the first observed frame of the current scene; image B is its latest frame. "
            "Recent_actions are trusted host input requests, not proof of visible movement. "
            "Keys w/s request forward/backward movement, a/d lateral movement, and mouse requests "
            "rotation. Choose only an allowed edge and return the supplied decision schema. "
            "stage_edge starts that edge's authored cues without changing the scene. "
            "commit_edge changes to its destination; no_event keeps observing. "
            "When no lead-in is active, choose which edge to stage using the heading question "
            "when several exits are possible. If heading is unclear, return no_event. "
            "Never select an exit merely because it is listed first. A single allowed edge "
            "can be staged once the scene is established and movement supports its route. "
            "For staging, respect lead_in_minimum_confidence and return no observations. "
            "active_lead_in_edge_id is authoritative host state. If set, consider only that "
            "edge and do not stage again; the host manages its cues. lead_in_stage is a "
            "zero-based cue index, not a visibility score. "
            "Use the supplied exit landmark and arrival criteria to decide when to commit. "
            "Commit only when the landmark is arrived or passed in image B and confidence "
            "meets minimum_confidence. The cut represents passage to the next scene. "
            "Cues and target descriptions express intended images; they do not prove arrival. "
            "If the landmark or the visible evidence is missing or ambiguous, return no_event. "
            "For a commit, copy the chosen edge's canonical required_observations IDs into "
            "observations only when its landmark arrival condition holds, and explain the "
            "visible evidence. Do not invent edges or observation IDs."
        )

    def _user_prompt(self, context: DirectorContext) -> str:
        criteria = []
        for edge_id in context.allowed_edge_ids:
            mark = self.hints.get(edge_id, {})
            landmark = mark.get("landmark")
            if not landmark:
                # A missing prepared landmark is a protocol/configuration error,
                # not an invitation to add another model call to this comparator.
                raise ValueError(f"landmark director requires a prepared landmark for {edge_id}")
            kind = mark.get("kind") or "reach"
            criteria.append({
                "edge_id": edge_id, "landmark": landmark, "hint": mark.get("hint", ""),
                "instructions": position_instructions(landmark, kind),
                "criteria": POSITION_CRITERIA if kind != "appear" else {
                    "arrived": "It is plainly present in image B.",
                    "not_visible": "It is absent, or only hinted at."},
            })
        extra = {"arrival_criteria": criteria}
        if len(criteria) > 1:
            # Reuse the existing heading wording, mapping exit labels to real
            # edge IDs. No decision-model request is sent by this function.
            heading = heading_request("unused", [c["landmark"] for c in criteria], b"", b"")
            extra["heading_question"] = heading["questions"]["heading"]
            extra["heading_edges"] = {f"exit_{i + 1}": c["edge_id"] for i, c in enumerate(criteria)}
        return super()._user_prompt(context) + "\nLandmark decision criteria:\n" + json.dumps(extra)
