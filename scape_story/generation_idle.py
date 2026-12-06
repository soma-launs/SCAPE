"""Pure policy for pausing an idle autoregressive live session."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GenerationIdleDecision:
    pause: bool
    reason: str
    threshold_seconds: float | None


def resolve_generation_idle(
    *,
    idle_seconds: float,
    terminal: bool,
    force_generation: bool,
    terminal_pause_seconds: float,
    nonterminal_pause_seconds: float,
) -> GenerationIdleDecision:
    """Choose whether the GPU loop should freeze on its last emitted frame.

    ``force_generation`` is true for a newly applied prompt/anchor/control. It
    wins for one boundary so the new conditioning always produces observable
    evidence before an idle pause can engage again.
    """

    for value, name in (
        (idle_seconds, "idle_seconds"),
        (terminal_pause_seconds, "terminal_pause_seconds"),
        (nonterminal_pause_seconds, "nonterminal_pause_seconds"),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number")
    if idle_seconds < 0:
        raise ValueError("idle_seconds must be non-negative")
    if terminal_pause_seconds <= 0 or nonterminal_pause_seconds <= 0:
        raise ValueError("generation pause thresholds must be positive")
    threshold = (
        float(terminal_pause_seconds)
        if terminal
        else float(nonterminal_pause_seconds)
    )
    if force_generation:
        return GenerationIdleDecision(
            pause=False,
            reason="control_requires_generation",
            threshold_seconds=threshold,
        )
    if idle_seconds < threshold:
        return GenerationIdleDecision(
            pause=False,
            reason="idle_grace",
            threshold_seconds=threshold,
        )
    return GenerationIdleDecision(
        pause=True,
        reason="terminal_idle" if terminal else "nonterminal_idle",
        threshold_seconds=threshold,
    )
