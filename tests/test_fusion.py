"""Tests for isitrealah/fusion.py's deterministic risk-scoring rules."""

from pathlib import Path
from unittest.mock import patch

from isitrealah.fusion import assess


@patch("isitrealah.fusion.assess_message")
@patch("isitrealah.fusion.assess_image")
def test_fake_image_and_multiple_patterns_gives_high_risk(mock_image, mock_message):
    mock_image.return_value = {"label": "fake", "confidence": 0.9}
    mock_message.return_value = {
        "patterns": ["urgency", "money_request"],
        "reason": "...",
    }

    result = assess(Path("x.jpg"), "urgent, send money now")

    assert result["risk_level"] == "high"


@patch("isitrealah.fusion.assess_message")
@patch("isitrealah.fusion.assess_image")
def test_real_image_and_no_patterns_gives_low_risk(mock_image, mock_message):
    mock_image.return_value = {"label": "real", "confidence": 0.95}
    mock_message.return_value = {"patterns": [], "reason": "..."}

    result = assess(Path("x.jpg"), "hi, how are you")

    assert result["risk_level"] == "low"


@patch("isitrealah.fusion.assess_message")
@patch("isitrealah.fusion.assess_image")
def test_fake_image_alone_gives_at_least_medium_risk(mock_image, mock_message):
    mock_image.return_value = {"label": "fake", "confidence": 0.8}
    mock_message.return_value = {"patterns": [], "reason": "..."}

    result = assess(Path("x.jpg"), "")

    assert result["risk_level"] in ("medium", "high")


@patch("isitrealah.fusion.assess_message")
@patch("isitrealah.fusion.assess_image")
def test_real_image_with_two_patterns_gives_at_least_medium_risk(
    mock_image, mock_message
):
    mock_image.return_value = {"label": "real", "confidence": 0.9}
    mock_message.return_value = {
        "patterns": ["authority_impersonation", "money_request"],
        "reason": "...",
    }

    result = assess(Path("x.jpg"), "this is the police, pay a fine now")

    assert result["risk_level"] in ("medium", "high")


@patch("isitrealah.fusion.assess_message")
@patch("isitrealah.fusion.assess_image")
def test_empty_message_skips_the_behavior_call_entirely(mock_image, mock_message):
    mock_image.return_value = {"label": "real", "confidence": 0.9}

    result = assess(Path("x.jpg"), "")

    mock_message.assert_not_called()
    assert result["behavior"]["patterns"] == []
