"""isitrealah: fuses a visual-authenticity signal with a language/behavioral
scam-pattern signal into one risk assessment for a screenshot someone is
unsure about."""

from isitrealah.behavior import BehaviorSignal, assess_message
from isitrealah.fusion import FusedAssessment, assess
from isitrealah.visual import VisualSignal, assess_image

__all__ = [
    "BehaviorSignal",
    "FusedAssessment",
    "VisualSignal",
    "assess",
    "assess_image",
    "assess_message",
]
