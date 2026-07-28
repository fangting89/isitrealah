"""Tests for isitrealah/visual.py's label mapping.

Mocked at the classifier boundary - no real model load/download in unit
tests, same reasoning as the other projects' test conventions (fast,
free, deterministic).
"""

from unittest.mock import patch

from PIL import Image

from isitrealah.visual import assess_image


@patch("isitrealah.visual._get_classifier")
def test_assess_image_maps_deepfake_label_to_fake(mock_get_classifier, tmp_path):
    image_path = tmp_path / "test.jpg"
    Image.new("RGB", (10, 10), "white").save(image_path)
    mock_get_classifier.return_value.return_value = [
        {"label": "Deepfake", "score": 0.9},
        {"label": "Realism", "score": 0.1},
    ]

    result = assess_image(image_path)

    assert result["label"] == "fake"
    assert result["confidence"] == 0.9


@patch("isitrealah.visual._get_classifier")
def test_assess_image_maps_realism_label_to_real(mock_get_classifier, tmp_path):
    image_path = tmp_path / "test.jpg"
    Image.new("RGB", (10, 10), "white").save(image_path)
    mock_get_classifier.return_value.return_value = [
        {"label": "Realism", "score": 0.85},
        {"label": "Deepfake", "score": 0.15},
    ]

    result = assess_image(image_path)

    assert result["label"] == "real"
    assert result["confidence"] == 0.85


@patch("isitrealah.visual._get_classifier")
def test_assess_image_picks_highest_scoring_prediction_regardless_of_order(
    mock_get_classifier, tmp_path
):
    image_path = tmp_path / "test.jpg"
    Image.new("RGB", (10, 10), "white").save(image_path)
    mock_get_classifier.return_value.return_value = [
        {"label": "Deepfake", "score": 0.3},
        {"label": "Realism", "score": 0.7},
    ]

    result = assess_image(image_path)

    assert result["label"] == "real"
    assert result["confidence"] == 0.7
