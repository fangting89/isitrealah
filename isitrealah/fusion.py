"""Fusion/decision layer: combines the visual and behavioral signals into
one risk assessment with a plain-language, actionable explanation.

This, together with the ablation study in `eval/run_eval.py`, is this
project's actual contribution - not either signal individually (the
visual signal is a wrapped pretrained model, the behavioral signal is a
deliberate reuse of readformeleh's gate pattern). Real scams typically
combine synthetic/manipulated media *with* social-engineering language
(the 2024 Arup deepfake-video-call fraud, US$25.6M, combined a deepfake
video call with urgency, authority impersonation, and a money request) -
a system that only checks one signal misses that combination.

Deliberately a simple, deterministic rule, not another LLM call: every
number here is explainable by inspection, which matters more for a
decision that tells someone whether to send money than a marginal
accuracy gain from a fancier combiner would.
"""

from pathlib import Path
from typing import Literal, TypedDict

from isitrealah.behavior import BehaviorSignal, assess_message
from isitrealah.visual import VisualSignal, assess_image

RiskLevel = Literal["low", "medium", "high"]

# Points toward the fused risk score. Not underscore-prefixed: eval/run_eval.py
# imports these directly so its ablation policies (visual-only,
# language-only) score against the exact same thresholds as the real
# fused decision, rather than a separately-maintained copy that could
# drift. A fake image alone is worth more than any single behavioral
# pattern alone (image forensics is the stronger individual signal per
# the eval's ablation), but a real image with multiple behavioral red
# flags can still add up to "high" - matching the real-world pattern that
# scams often work even with genuine footage (e.g. a real photo/video
# paired with a fabricated urgent story).
FAKE_IMAGE_POINTS = 2
PATTERN_POINTS = 1
HIGH_RISK_THRESHOLD = 3
MEDIUM_RISK_THRESHOLD = 1


class FusedAssessment(TypedDict):
    """The combined risk assessment for one (image, message) pair.

    Attributes:
        risk_level: "low", "medium", or "high".
        visual: The underlying visual-authenticity signal.
        behavior: The underlying language/behavioral signal.
        explanation: Plain-language summary of what drove the assessment.
        recommendation: A concrete next action, not just a score.
    """

    risk_level: RiskLevel
    visual: VisualSignal
    behavior: BehaviorSignal
    explanation: str
    recommendation: str


def _score(visual: VisualSignal, behavior: BehaviorSignal) -> int:
    points = PATTERN_POINTS * len(behavior["patterns"])
    if visual["label"] == "fake":
        points += FAKE_IMAGE_POINTS
    return points


def risk_level_for_score(score: int) -> RiskLevel:
    """Maps a raw point score to a risk level - shared with
    eval/run_eval.py's ablation policies so they use the identical
    thresholds as the real fused decision."""
    if score >= HIGH_RISK_THRESHOLD:
        return "high"
    if score >= MEDIUM_RISK_THRESHOLD:
        return "medium"
    return "low"


def _explanation(visual: VisualSignal, behavior: BehaviorSignal) -> str:
    parts = []
    if visual["label"] == "fake":
        parts.append(
            f"the image shows signs of being AI-generated or manipulated "
            f"(confidence {visual['confidence']:.0%})"
        )
    else:
        parts.append(
            f"the image doesn't show obvious signs of manipulation "
            f"(confidence {visual['confidence']:.0%})"
        )
    if behavior["patterns"]:
        pattern_text = ", ".join(p.replace("_", " ") for p in behavior["patterns"])
        parts.append(f"the message shows: {pattern_text}")
    else:
        parts.append("the message doesn't show common scam-language patterns")
    return "; ".join(parts) + "."


def _recommendation(risk_level: RiskLevel) -> str:
    if risk_level == "high":
        return (
            "Don't act on this yet. Don't send money or personal details. "
            "Verify by contacting the person or organization directly, using "
            "a phone number or channel you already know and trust, not one "
            "given in this message."
        )
    if risk_level == "medium":
        return (
            "Be cautious. Verify independently before acting on anything this "
            "asks for, especially a money or personal-detail request."
        )
    return (
        "No strong warning signs found, but if anything about it still feels "
        "off, it's still worth a second opinion from someone you trust."
    )


def assess(image_path: Path, message: str) -> FusedAssessment:
    """Runs both signals and fuses them into one risk assessment.

    Args:
        image_path: Path to the screenshot/image to check.
        message: Any accompanying caption/message text (can be empty).

    Returns:
        The fused risk assessment: level, both underlying signals, a
        plain-language explanation, and a concrete recommendation.
    """
    visual = assess_image(image_path)
    behavior = (
        assess_message(message)
        if message.strip()
        else BehaviorSignal(patterns=[], reason="No accompanying message text.")
    )
    risk_level = risk_level_for_score(_score(visual, behavior))
    return FusedAssessment(
        risk_level=risk_level,
        visual=visual,
        behavior=behavior,
        explanation=_explanation(visual, behavior),
        recommendation=_recommendation(risk_level),
    )
