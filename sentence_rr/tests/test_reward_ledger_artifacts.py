from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
LEDGER_DIR = (
    REPOSITORY_ROOT / "artifacts" / "ideal_reference" / "all_skip_reward_ledger"
)


def test_reward_ledger_artifact_components_strictly_sum() -> None:
    """T7a test 19: recompute every S1 artifact episode, not a synthetic ledger."""

    summary_path = LEDGER_DIR / "summary.json"
    assert summary_path.is_file(), f"missing S1 reward-ledger artifact: {summary_path}"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    strict = summary["strict_sum_check"]
    tolerance = float(strict["tolerance"])
    assert summary["schema_version"] == "reward-ledger-v1"
    assert strict["passed"] is True
    assert tolerance == 1e-9

    recorded_hashes = summary["artifact_sha256"]
    assert recorded_hashes
    for filename, expected_hash in recorded_hashes.items():
        artifact = LEDGER_DIR / filename
        assert artifact.is_file(), f"summary references missing artifact: {artifact}"
        assert sha256(artifact.read_bytes()).hexdigest() == expected_hash

    ledger_paths = sorted(LEDGER_DIR.glob("ledger_*.jsonl"))
    assert [path.name for path in ledger_paths] == [
        "ledger_all_read.jsonl",
        "ledger_all_skip.jsonl",
        "ledger_current_PPO.jsonl",
        "ledger_immediate_stop.jsonl",
    ]

    episodes: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for path in ledger_paths:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                assert line.strip(), f"blank JSONL row at {path}:{line_number}"
                row = json.loads(line)
                episodes[(str(row["policy"]), int(row["episode_index"]))].append(
                    row
                )

    expected_episode_count = sum(
        int(policy["episodes"]) for policy in summary["policies"].values()
    )
    assert len(episodes) == expected_episode_count == strict["episodes_checked"] == 400

    step_plus_terminal_errors: list[float] = []
    cumulative_errors: list[float] = []
    signed_component_errors: list[float] = []
    for episode_key, rows in episodes.items():
        rows.sort(key=lambda row: int(row["step"]))
        assert [int(row["step"]) for row in rows] == list(
            range(1, len(rows) + 1)
        ), episode_key
        assert bool(rows[-1]["terminated"] or rows[-1]["truncated"]), episode_key

        recorded_returns = {float(row["episode_total_return"]) for row in rows}
        assert len(recorded_returns) == 1, episode_key
        episode_return = recorded_returns.pop()

        for row in rows:
            row_sum = math.fsum(
                (float(row["step_reward"]), float(row["terminal_reward"]))
            )
            assert math.isclose(
                row_sum,
                float(row["returned_reward"]),
                rel_tol=0.0,
                abs_tol=tolerance,
            ), (episode_key, row["step"])

        step_sum = math.fsum(float(row["step_reward"]) for row in rows)
        terminal_sum = math.fsum(float(row["terminal_reward"]) for row in rows)
        step_plus_terminal_errors.append(
            abs(math.fsum((step_sum, terminal_sum)) - episode_return)
        )
        cumulative_errors.append(
            abs(float(rows[-1]["total_return"]) - episode_return)
        )

        terminal_row = rows[-1]
        signed_sum = math.fsum(
            (
                -math.fsum(float(row["time_cost"]) for row in rows),
                -math.fsum(float(row["effort_cost"]) for row in rows),
                float(terminal_row["comprehension_utility"]),
                float(terminal_row["missed_information_penalty"]),
                float(terminal_row["overtime_penalty"]),
                float(terminal_row["deadline_miss_penalty"]),
            )
        )
        signed_component_errors.append(abs(signed_sum - episode_return))

    observed_maxima = {
        "maximum_absolute_step_plus_terminal_error": max(step_plus_terminal_errors),
        "maximum_absolute_cumulative_return_error": max(cumulative_errors),
        "maximum_absolute_signed_component_error": max(signed_component_errors),
    }
    for field, observed in observed_maxima.items():
        assert observed <= tolerance, (field, observed)
        assert math.isclose(
            observed,
            float(strict[field]),
            rel_tol=0.0,
            abs_tol=1e-15,
        ), field
