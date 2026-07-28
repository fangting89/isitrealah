"""Tests for isitrealah/behavior.py.

Mocked at lehcore.call_structured, the same boundary lehcore's own test
suite already exercises directly (forced tool_choice/temperature=0 is
lehcore's responsibility to guarantee, tested there; here we only test
that this module wires up the right tool/schema and maps the result
correctly).
"""

from unittest.mock import patch

from isitrealah.behavior import _TOOL, BehaviorSignal, assess_message


@patch("isitrealah.behavior.call_structured")
def test_assess_message_returns_detected_patterns(mock_call_structured):
    mock_call_structured.return_value = {
        "patterns": ["urgency", "money_request"],
        "reason": "Asks for urgent payment.",
    }

    result = assess_message("Send money now or your account will be frozen!")

    assert result == BehaviorSignal(
        patterns=["urgency", "money_request"], reason="Asks for urgent payment."
    )


@patch("isitrealah.behavior.call_structured")
def test_assess_message_returns_empty_patterns_for_benign_text(mock_call_structured):
    mock_call_structured.return_value = {"patterns": [], "reason": "Ordinary greeting."}

    result = assess_message("Hi, how are you?")

    assert result["patterns"] == []


@patch("isitrealah.behavior.call_structured")
def test_assess_message_calls_the_expected_tool(mock_call_structured):
    mock_call_structured.return_value = {"patterns": [], "reason": "Benign."}

    assess_message("Hello")

    _, kwargs = mock_call_structured.call_args
    assert kwargs["tool"] == _TOOL
    assert kwargs["messages"] == [{"role": "user", "content": "Hello"}]


def test_tool_schema_pattern_enum_matches_all_patterns():
    schema_enum = set(_TOOL["input_schema"]["properties"]["patterns"]["items"]["enum"])
    assert schema_enum == {
        "urgency",
        "secrecy_request",
        "authority_impersonation",
        "money_request",
    }
