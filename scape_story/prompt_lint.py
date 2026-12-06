"""Advisory lint for story-graph prompts before they cost a GPU run.

Each check maps to a failure documented in a real rollout
(docs/SCAPE_STORY_GRAPH_ROLLOUT.md, docs/LINGBOT_LONG_PROMPT_ONLY_BENCH.md):
readable text renders garbled, third-person figures break the first-person
POV and persist across scenes, editing verbs are non-diegetic for a world
model, and a missing background_prompt means every prompt swap replaces
100% of the text conditioning. Findings are advisory — the runtime never
rejects a graph over them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .contracts import StoryGraph

_READABLE_TEXT = re.compile(
    r"\b(sign|signs|text|letters?|writing|inscription|caption|subtitle|label"
    r"|screen (?:showing|displaying|reading)|monitor (?:showing|displaying)"
    r"|words?)\b",
    re.IGNORECASE,
)
_THIRD_PERSON = re.compile(
    r"\b(a (?:man|woman|person|figure|soldier|guard|worker)|men|women|people"
    r"|figures|crowd|someone|somebody|characters?)\b",
    re.IGNORECASE,
)
_NON_DIEGETIC = re.compile(
    r"\b(cuts? to|dissolves?|fades? (?:in|out|to)|montage|scene transition"
    r"|camera (?:cuts|switches)|smash cut|jump cut)\b",
    re.IGNORECASE,
)
_FIRST_PERSON = re.compile(
    r"\b(first[- ]person|pov|point of view|eye[- ]level)\b",
    re.IGNORECASE,
)
# A negation word with no sentence boundary before the match keeps negated
# lists ("no recognizable room, ..., text, or image") from being flagged.
_NEGATED = re.compile(r"\b(no|without|never|avoid|not)\b[^.;!?]*$", re.IGNORECASE)


def _positive_search(pattern: re.Pattern[str], prompt: str) -> re.Match[str] | None:
    """First match not preceded by a negation ("no text" is a ban, not a request)."""
    for match in pattern.finditer(prompt):
        if not _NEGATED.search(prompt[max(0, match.start() - 80):match.start()]):
            return match
    return None


@dataclass(frozen=True)
class LintFinding:
    code: str
    node_id: str | None
    message: str

    def __str__(self) -> str:
        where = self.node_id if self.node_id is not None else "graph"
        return f"[{self.code}] {where}: {self.message}"


def lint_story_graph(graph: StoryGraph) -> list[LintFinding]:
    findings: list[LintFinding] = []
    background = graph.background_prompt.strip()
    if not background:
        findings.append(
            LintFinding(
                "missing_background",
                None,
                "no background_prompt: every prompt swap replaces 100% of the "
                "text conditioning, so world identity (style, place, POV) is "
                "dropped at the first transition",
            )
        )
    elif not _FIRST_PERSON.search(background):
        findings.append(
            LintFinding(
                "background_no_pov",
                None,
                "background_prompt does not pin a first-person eye-level "
                "camera; rollouts have drifted to third-person without it",
            )
        )
    for node in graph.nodes.values():
        prompt = node.prompt
        if background and prompt.strip().startswith(background):
            findings.append(
                LintFinding(
                    "background_duplicated",
                    node.id,
                    "prompt restates background_prompt; keep node prompts "
                    "scene-specific (the runtime prefixes the background)",
                )
            )
        match = _positive_search(_READABLE_TEXT, prompt)
        if match:
            findings.append(
                LintFinding(
                    "readable_text",
                    node.id,
                    f"mentions {match.group(0)!r}: the world model renders "
                    "garbled glyphs for requested text",
                )
            )
        match = _positive_search(_THIRD_PERSON, prompt)
        if match:
            findings.append(
                LintFinding(
                    "third_person_figures",
                    node.id,
                    f"mentions {match.group(0)!r}: visible figures break the "
                    "first-person POV and tend to persist across scenes",
                )
            )
        match = _NON_DIEGETIC.search(prompt)
        if match:
            findings.append(
                LintFinding(
                    "non_diegetic",
                    node.id,
                    f"mentions {match.group(0)!r}: editing language is not "
                    "world-model text; describe an in-world visual change",
                )
            )
    for edge in graph.edges.values():
        if edge.lead_in is None:
            continue
        if not edge.required_observations:
            findings.append(
                LintFinding(
                    "lead_in_no_observation",
                    f"edge:{edge.id}",
                    "lead-in has no required_observations, so the director "
                    "cannot visually distinguish staging from commit",
                )
            )
        for stage_index, prompt in enumerate(edge.lead_in.prompts):
            location = f"edge:{edge.id}:lead_in:{stage_index}"
            match = _positive_search(_READABLE_TEXT, prompt)
            if match:
                findings.append(
                    LintFinding(
                        "lead_in_readable_text",
                        location,
                        f"mentions {match.group(0)!r}: use a visual landmark "
                        "rather than generated writing",
                    )
                )
            match = _NON_DIEGETIC.search(prompt)
            if match:
                findings.append(
                    LintFinding(
                        "lead_in_non_diegetic",
                        location,
                        f"mentions {match.group(0)!r}: describe an in-world "
                        "cue rather than an edit or transition",
                    )
                )
    return findings
