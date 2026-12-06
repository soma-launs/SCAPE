"""Check that the saved inputs for every reported comparison are present."""
import json
from pathlib import Path

JUDGES = ("anthropic_claude-sonnet-5.5", "google_gemini-3.1-pro-preview", "openai_gpt-5.6-sol")


def require_input(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f"Missing or empty reproduction input: {path}")


def packet_ids(path: Path) -> set[str]:
    require_input(path)
    return {json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines()}


def check_study(data: Path, arms: tuple[str, ...], world_count: int, packet_count: int,
                *, branching: bool = False) -> None:
    if arms:
        index = data / "worlds.json"
        require_input(index)
        worlds = json.loads(index.read_text(encoding="utf-8"))
        if len(worlds) != world_count:
            raise SystemExit(f"{index}: expected {world_count} worlds, found {len(worlds)}")
        if branching and sum(entry["usable"] for entry in worlds.values()) != 15:
            raise SystemExit(f"{index}: expected 15 usable branching worlds")
        for world, entry in worlds.items():
            if branching and not entry["usable"]:
                continue
            for arm in arms:
                for suffix in ("_L", "_R") if branching else ("",):
                    run = data / "runs" / f"{world}_{arm}{suffix}"
                    require_input(run / "run.json")
                    if not branching:
                        require_input(run / "story.jsonl")

    packets = data / "packets" / "packets.jsonl"
    ids = packet_ids(packets)
    if len(ids) != packet_count:
        raise SystemExit(f"{packets}: expected {packet_count} distinct packets, found {len(ids)}")
    for judge in JUDGES:
        answers = data / "packets" / f"answers-{judge}.jsonl"
        missing = ids - packet_ids(answers)
        if missing:
            raise SystemExit(f"{answers}: missing {len(missing)} recorded answers")


if __name__ == "__main__":
    root = Path(__file__).parent
    check_study(root / "observer_v4_study/data", ("CLK", "OBS", "DEC", "D35", "GFL"), 32, 917)
    check_study(root / "observer_v4_study/data_rep2", ("CLK", "OBS", "DEC"), 32, 564)
    check_study(root / "observer_v4_study/data/timer_curve", (), 0, 267)
    check_study(root / "branch_study/data", ("OBS", "HED", "DEC"), 16, 180, branching=True)
    check_study(root / "branch_study/data_swapped", ("OBS",), 16, 60, branching=True)
    check_study(root / "landmark_director_study/data/chain", ("LMD",), 32, 190)
    check_study(root / "landmark_director_study/data/fork", ("LMD",), 15, 60, branching=True)
