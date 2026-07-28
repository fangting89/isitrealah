"""Visual authenticity signal: is this image itself AI-generated/manipulated?

This is the genuinely novel signal in this project (as opposed to
`behavior.py`, which is deliberate, cited reuse of readformeleh's
classification pattern) - a fundamentally different task from
readformeleh's OCR-and-comprehension vision use. readformeleh never asks
whether a letter photo itself was faked; the photo is always assumed
genuine, and the question is about the *content*. Here, the question is
about the pixels themselves: was this specific image synthesized?

Wraps a pretrained image-forensics classifier
(`prithivMLmods/Deep-Fake-Detector-v2-Model`, ViT-base, Apache-2.0) rather
than training one - no training data/compute is needed for this signal at
all, which is what keeps this project feasible on a personal laptop.
Verified directly (not assumed) that the model's labels are "Realism" and
"Deepfake" (`id2label={0: "Realism", 1: "Deepfake"}`), not the "Real"/
"Fake" strings a reader might guess.
"""

from pathlib import Path
from typing import Literal, TypedDict

from transformers import pipeline
from transformers.pipelines import ImageClassificationPipeline

_MODEL_NAME = "prithivMLmods/Deep-Fake-Detector-v2-Model"

VisualLabel = Literal["real", "fake"]

_LABEL_MAP: dict[str, VisualLabel] = {
    "Realism": "real",
    "Deepfake": "fake",
}


class VisualSignal(TypedDict):
    """The visual-authenticity signal for one image.

    Attributes:
        label: "real" or "fake", the model's top prediction.
        confidence: The model's confidence in `label` (0-1).
    """

    label: VisualLabel
    confidence: float


_classifier: ImageClassificationPipeline | None = None


def _get_classifier() -> ImageClassificationPipeline:
    """Lazily loads the pretrained classifier once per process.

    Not loaded at import time: importing this module (e.g. for a quick
    unit test of `behavior.py`) shouldn't force a model download/load.

    Returns:
        The cached `transformers` image-classification pipeline.
    """
    global _classifier
    if _classifier is None:
        _classifier = pipeline("image-classification", model=_MODEL_NAME)
    return _classifier


def assess_image(image_path: Path) -> VisualSignal:
    """Assesses whether an image shows signs of being AI-generated/manipulated.

    Args:
        image_path: Path to the image file (any format Pillow can read).

    Returns:
        The predicted label ("real"/"fake") and the model's confidence
        in it.
    """
    classifier = _get_classifier()
    predictions = classifier(str(image_path))
    top = max(predictions, key=lambda p: p["score"])
    return VisualSignal(label=_LABEL_MAP[top["label"]], confidence=top["score"])
