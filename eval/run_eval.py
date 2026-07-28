"""Eval harness: scores visual-only, language-only, and fused accuracy
separately against the hand-built benchmark (`data/benchmark.py`) - the
ablation that's this project's actual headline result, not either signal
individually.

Deterministic scoring throughout, no LLM-as-judge: the visual signal is
scored by exact label match, the language signal by whether any pattern
was detected when one was expected, and risk-level policies by exact
match against a fixed, hand-assigned ground-truth risk level per
scenario.

To directly answer "does fusion help over either signal alone", this
re-derives what a visual-only policy and a language-only policy would
each have predicted (using the same point-scoring rule as the real fused
policy in `isitrealah/fusion.py`, just zeroing out the other signal's
contribution), and scores all three against the same ground truth.

Usage: uv run python -m eval.run_eval
"""

import json
from pathlib import Path
from typing import Literal, TypedDict

from data.benchmark import SCENARIOS, RiskLevel, Scenario
from isitrealah.behavior import assess_message
from isitrealah.fusion import FAKE_IMAGE_POINTS, PATTERN_POINTS, risk_level_for_score
from isitrealah.visual import assess_image

RESULTS_DIR = Path(__file__).resolve().parent / "results"

Policy = Literal["visual_only", "language_only", "fused"]


class ScenarioResult(TypedDict):
    name: str
    expected_visual_label: str
    predicted_visual_label: str
    visual_correct: bool
    expected_has_scam_language: bool
    predicted_has_scam_language: bool
    language_correct: bool
    expected_risk_level: RiskLevel
    visual_only_risk: RiskLevel
    language_only_risk: RiskLevel
    fused_risk: RiskLevel
    visual_only_correct: bool
    language_only_correct: bool
    fused_correct: bool


def _score_scenario(scenario: Scenario) -> ScenarioResult:
    # Calls each signal exactly once - visual_only/language_only/fused are
    # all derived from these same two results, not recomputed via
    # isitrealah.fusion.assess() (which would call both signals again).
    visual = assess_image(scenario.image_path)
    behavior = (
        assess_message(scenario.message)
        if scenario.message.strip()
        else {"patterns": [], "reason": "No accompanying message text."}
    )

    fake_points = FAKE_IMAGE_POINTS if visual["label"] == "fake" else 0
    pattern_points = PATTERN_POINTS * len(behavior["patterns"])
    visual_only_risk = risk_level_for_score(fake_points)
    language_only_risk = risk_level_for_score(pattern_points)
    fused_risk = risk_level_for_score(fake_points + pattern_points)
    has_scam_language = len(behavior["patterns"]) > 0

    return ScenarioResult(
        name=scenario.name,
        expected_visual_label=scenario.expected_visual_label,
        predicted_visual_label=visual["label"],
        visual_correct=visual["label"] == scenario.expected_visual_label,
        expected_has_scam_language=scenario.expected_has_scam_language,
        predicted_has_scam_language=has_scam_language,
        language_correct=has_scam_language == scenario.expected_has_scam_language,
        expected_risk_level=scenario.expected_risk_level,
        visual_only_risk=visual_only_risk,
        language_only_risk=language_only_risk,
        fused_risk=fused_risk,
        visual_only_correct=visual_only_risk == scenario.expected_risk_level,
        language_only_correct=language_only_risk == scenario.expected_risk_level,
        fused_correct=fused_risk == scenario.expected_risk_level,
    )


def _rate(results: list[ScenarioResult], key: str) -> float:
    return round(sum(bool(r[key]) for r in results) / len(results), 3)


def main() -> None:
    """Scores every benchmark scenario and writes the ablation report."""
    print(f"Running eval ({len(SCENARIOS)} scenarios)...")
    results = [_score_scenario(scenario) for scenario in SCENARIOS]

    report = {
        "scenarios_scored": len(results),
        "visual_signal_accuracy": _rate(results, "visual_correct"),
        "language_signal_accuracy": _rate(results, "language_correct"),
        "ablation": {
            "visual_only_policy_accuracy": _rate(results, "visual_only_correct"),
            "language_only_policy_accuracy": _rate(results, "language_only_correct"),
            "fused_policy_accuracy": _rate(results, "fused_correct"),
        },
        "results": results,
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / "latest.json"
    out_path.write_text(json.dumps(report, indent=2))

    print("\n=== Signal-level accuracy ===")
    print(f"  visual signal (real/fake label):      {report['visual_signal_accuracy']}")
    print(
        f"  language signal (scam pattern y/n):    {report['language_signal_accuracy']}"
    )

    print("\n=== Ablation: risk-level policy accuracy vs. ground truth ===")
    for policy, acc in report["ablation"].items():
        print(f"  {policy:32s} {acc}")

    print(f"\nFull results written to {out_path}")


if __name__ == "__main__":
    main()
