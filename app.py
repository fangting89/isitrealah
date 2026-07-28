"""Streamlit demo: upload a screenshot (or try a benchmark example) and
get a fused risk assessment.

Unlike readformeleh's demo (scoped to pre-loaded samples only, since every
call costs Claude *vision* tokens), this demo accepts live image uploads:
the visual-authenticity signal (`isitrealah/visual.py`) runs entirely
locally via a pretrained classifier, no API call and no per-analysis
vision cost at all. Only the accompanying message text touches the Claude
API (`isitrealah/behavior.py`, cheap text-only Haiku calls) - so allowing
uploads here doesn't reopen the cost/privacy problem that justified
readformeleh's stricter scoping. Still rate-capped per session
(MAX_ASSESSMENTS_PER_SESSION) as a cost control on the text-signal side,
same reasoning as the other two projects' demos.

Input is a single screenshot, not separate "image" and "letter" fields:
a screenshot of a suspicious post/forwarded video/chat message naturally
contains both the visual content and any caption/chat text in one image,
matching how people actually behave (screenshotting something suspicious
to ask a family member "is this real?").

Run with: uv run streamlit run app.py
"""

import os
import tempfile
from pathlib import Path

import streamlit as st

from data.benchmark import SCENARIOS
from isitrealah.fusion import assess

MAX_ASSESSMENTS_PER_SESSION = 20

DISCLAIMER = (
    "Independent personal portfolio project. Not a substitute for "
    "professional verification of suspicious content - if in doubt, "
    "contact ScamShield (1799) or verify independently."
)

st.set_page_config(page_title="isitrealah", page_icon="🔍")
st.title("AI-Content & Scam-Risk Checker")
st.caption("isitrealah")
st.caption(
    "Upload a screenshot you're unsure about - is the image itself real, "
    "and does the accompanying message show scam-like patterns?"
)
st.caption(f"⚠️ {DISCLAIMER}")

with st.sidebar:
    st.header("About isitrealah")
    st.write(
        "Fuses a visual-authenticity signal (is this image AI-generated or "
        "manipulated?) with a language signal (does the message show "
        "urgency, secrecy requests, authority impersonation, or money "
        "requests?) into one risk assessment - because real scams "
        "typically combine both. The 2024 Arup deepfake-video-call fraud "
        "(US$25.6M) combined synthetic media *with* social-engineering "
        "language; checking only one signal misses that combination."
    )
    st.write(
        "Built after watching my grandmother consume AI-generated content "
        "without realizing it wasn't real."
    )
    st.divider()
    st.caption(DISCLAIMER)
    st.caption("[Source on GitHub](https://github.com/fangting89/isitrealah)")

mode = st.radio("Mode", ["Upload your own", "Try an example"], horizontal=True)

image_path: Path | None = None
message = ""

if mode == "Upload your own":
    uploaded = st.file_uploader(
        "Upload a screenshot or photo", type=["jpg", "jpeg", "png", "webp"]
    )
    message = st.text_area(
        "Accompanying message (optional)",
        placeholder=(
            "The caption or chat message that came with this image, if any "
            "- e.g. 'urgent, please transfer $500 today'"
        ),
    )
    if uploaded is not None:
        # A per-session-unique temp file, not a fixed shared path: Streamlit
        # Community Cloud runs one process for all sessions, so a fixed
        # path would let two concurrent uploads race/overwrite each other.
        if "upload_temp_path" not in st.session_state:
            fd, path = tempfile.mkstemp(suffix=".jpg")
            os.close(fd)
            st.session_state.upload_temp_path = path
        Path(st.session_state.upload_temp_path).write_bytes(uploaded.getvalue())
        image_path = Path(st.session_state.upload_temp_path)
        st.image(uploaded, width=280)
else:
    scenario_by_label = {s.name.replace("_", " ").title(): s for s in SCENARIOS}
    chosen_label = st.selectbox("Choose an example scenario", list(scenario_by_label))
    chosen = scenario_by_label[chosen_label]
    image_path = chosen.image_path
    message = chosen.message
    st.image(str(image_path), width=280)
    st.text_area("Message", value=message or "(no accompanying message)", disabled=True)

assessments_used = st.session_state.get("assessments_used", 0)
at_cap = assessments_used >= MAX_ASSESSMENTS_PER_SESSION

if at_cap:
    st.button("Check this", type="primary", disabled=True)
    st.caption(
        f"⚠️ This demo caps checks at {MAX_ASSESSMENTS_PER_SESSION} per "
        "session to control API cost. Refresh the page to reset."
    )
elif st.button("Check this", type="primary", disabled=image_path is None):
    st.session_state.assessments_used = assessments_used + 1
    with st.spinner("Checking the image and message..."):
        result = assess(image_path, message)

    risk_colors = {"low": st.success, "medium": st.warning, "high": st.error}
    risk_colors[result["risk_level"]](f"Risk level: **{result['risk_level'].upper()}**")

    st.write(result["explanation"])
    st.info(result["recommendation"])

    with st.expander("Signal details"):
        st.write(
            f"**Visual:** `{result['visual']['label']}` "
            f"(confidence {result['visual']['confidence']:.0%})"
        )
        if result["behavior"]["patterns"]:
            st.write(
                "**Language patterns detected:** "
                + ", ".join(p.replace("_", " ") for p in result["behavior"]["patterns"])
            )
        else:
            st.write("**Language patterns detected:** none")
        st.caption(result["behavior"]["reason"])
