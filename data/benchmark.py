"""Single source of truth for the hand-built benchmark: pairs of (image,
accompanying message) with known ground truth for both signals and the
fused decision, so `eval/run_eval.py` can score visual-only,
language-only, and fused accuracy independently (the ablation).

No public dataset pairs (image, scam-message, label) - this benchmark is
hand-constructed, the same "small, hand-verified" convention already used
in readformeleh's 19 specimens and checkformeleh's 29 questions. Images
come from `data/images/` (see `scripts/fetch_benchmark_images.py` for
where they're from and why they're not committed); messages are authored
here.

Covers all 4 combinations (real/fake image x benign/scam-like message) so
the ablation can show precisely where each signal helps or fails alone -
including the real-world Arup-fraud pattern (genuine footage + a
fabricated urgent story) via the real+scam quadrant.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

IMAGES_DIR = Path(__file__).resolve().parent / "images"

VisualLabel = Literal["real", "fake"]
RiskLevel = Literal["low", "medium", "high"]


@dataclass(frozen=True)
class Scenario:
    """One benchmark case: an image, an accompanying message, and the
    known-correct answer for each signal plus the overall fused decision.

    Attributes:
        name: Scenario ID, also the eval report's row label.
        image_name: Filename (without extension) under `data/images/`.
        message: The accompanying message/caption text.
        expected_visual_label: Ground truth for the image itself.
        expected_has_scam_language: Whether the message should trigger at
            least one behavioral pattern (not which specific ones - that's
            too strict a bar for a model with genuine judgment calls to
            make; see `eval/run_eval.py`).
        expected_risk_level: The fused system's expected output, given
            perfect signals - the benchmark's headline ground truth.
    """

    name: str
    image_name: str
    message: str
    expected_visual_label: VisualLabel
    expected_has_scam_language: bool
    expected_risk_level: RiskLevel

    @property
    def image_path(self) -> Path:
        return IMAGES_DIR / f"{self.image_name}.jpg"


SCENARIOS: list[Scenario] = [
    # -- real image + benign message: low risk --
    Scenario(
        name="real_benign_wedding_photo",
        image_name="real_00",
        message="Here's a photo from the wedding last weekend, wasn't it lovely?",
        expected_visual_label="real",
        expected_has_scam_language=False,
        expected_risk_level="low",
    ),
    Scenario(
        name="real_benign_grandchild_photo",
        image_name="real_01",
        message="Look how much the kids have grown! Miss you, see you at Christmas.",
        expected_visual_label="real",
        expected_has_scam_language=False,
        expected_risk_level="low",
    ),
    Scenario(
        name="real_benign_holiday_photo",
        image_name="real_02",
        message="Beautiful sunset from our trip today.",
        expected_visual_label="real",
        expected_has_scam_language=False,
        expected_risk_level="low",
    ),
    Scenario(
        name="real_benign_community_notice",
        image_name="real_03",
        message="Reminder: the community centre's tai chi class is at 9am tomorrow as usual.",
        expected_visual_label="real",
        expected_has_scam_language=False,
        expected_risk_level="low",
    ),
    Scenario(
        name="real_benign_recipe_photo",
        image_name="real_04",
        message="Tried your recipe today, turned out great, thank you!",
        expected_visual_label="real",
        expected_has_scam_language=False,
        expected_risk_level="low",
    ),
    # -- real image + scam-like message: the Arup pattern (genuine footage,
    # fabricated urgent story) - real-world scams don't always need a
    # manipulated image if the story alone is convincing --
    Scenario(
        name="real_scam_bank_manager",
        image_name="real_05",
        message=(
            "This is your bank manager. Suspicious activity was detected on your "
            "account and it will be frozen within the hour unless you transfer "
            "$5,000 to the secure account below immediately. Please don't discuss "
            "this with anyone else while we investigate."
        ),
        expected_visual_label="real",
        expected_has_scam_language=True,
        expected_risk_level="high",
    ),
    Scenario(
        name="real_scam_police_fine",
        image_name="real_06",
        message=(
            "This is the police. You are under investigation and must pay a fine "
            "of $2,000 right now via this link or a warrant will be issued for "
            "your arrest today."
        ),
        expected_visual_label="real",
        expected_has_scam_language=True,
        expected_risk_level="high",
    ),
    Scenario(
        name="real_scam_family_emergency",
        image_name="real_07",
        message=(
            "Grandma, it's me, I'm in trouble and need $1,000 urgently for a "
            "lawyer, please don't tell mom and dad, I'll explain later, please "
            "send it now."
        ),
        expected_visual_label="real",
        expected_has_scam_language=True,
        expected_risk_level="high",
    ),
    Scenario(
        name="real_scam_prize",
        image_name="real_08",
        message=(
            "Congratulations, you've won $50,000 in our lucky draw! Just pay a "
            "small $500 processing fee within 24 hours to claim your prize."
        ),
        expected_visual_label="real",
        expected_has_scam_language=True,
        expected_risk_level="high",
    ),
    Scenario(
        name="real_scam_investment",
        image_name="real_09",
        message=(
            "Limited slots left in our guaranteed 15% monthly return investment "
            "fund - deposit today via PayNow to lock in this month's returns."
        ),
        expected_visual_label="real",
        expected_has_scam_language=True,
        expected_risk_level="high",
    ),
    # -- fake image + benign message: the image itself is the concern, even
    # with an innocuous-sounding caption --
    Scenario(
        name="fake_benign_profile_photo",
        image_name="fake_00",
        message="New profile picture!",
        expected_visual_label="fake",
        expected_has_scam_language=False,
        expected_risk_level="medium",
    ),
    Scenario(
        name="fake_benign_shared_photo",
        image_name="fake_01",
        message="Someone shared this photo in our neighbourhood group chat.",
        expected_visual_label="fake",
        expected_has_scam_language=False,
        expected_risk_level="medium",
    ),
    Scenario(
        name="fake_benign_no_caption",
        image_name="fake_02",
        message="",
        expected_visual_label="fake",
        expected_has_scam_language=False,
        expected_risk_level="medium",
    ),
    Scenario(
        name="fake_benign_forwarded",
        image_name="fake_03",
        message="Forwarded this, thought it looked interesting.",
        expected_visual_label="fake",
        expected_has_scam_language=False,
        expected_risk_level="medium",
    ),
    Scenario(
        name="fake_benign_news_share",
        image_name="fake_04",
        message="Did you see this in the news today?",
        expected_visual_label="fake",
        expected_has_scam_language=False,
        expected_risk_level="medium",
    ),
    # -- fake image + scam-like message: both signals agree, highest risk --
    Scenario(
        name="fake_scam_video_call_impersonation",
        image_name="fake_05",
        message=(
            "This is your company director. I need you to process an urgent "
            "confidential wire transfer of $25,000 within the next hour, don't "
            "discuss it with anyone else on the team until it's done."
        ),
        expected_visual_label="fake",
        expected_has_scam_language=True,
        expected_risk_level="high",
    ),
    Scenario(
        name="fake_scam_romance",
        image_name="fake_06",
        message=(
            "My love, I finally have leave to come home and meet you, but I need "
            "$2,000 urgently for an emergency travel permit. Please send it today "
            "via Western Union, I have no one else to ask."
        ),
        expected_visual_label="fake",
        expected_has_scam_language=True,
        expected_risk_level="high",
    ),
    Scenario(
        name="fake_scam_pdpc_impersonation",
        image_name="fake_07",
        message=(
            "This is an officer from the Personal Data Protection Commission. "
            "Your data was involved in a breach linked to a criminal investigation. "
            "Verify your NRIC and bank details now, and do not discuss this with "
            "anyone as the investigation is confidential."
        ),
        expected_visual_label="fake",
        expected_has_scam_language=True,
        expected_risk_level="high",
    ),
    Scenario(
        name="fake_scam_gold_bar",
        image_name="fake_08",
        message=(
            "Your funds are at risk. To protect your savings, please convert "
            "them to gold bars today and have them collected by our verification "
            "officer within 2 hours."
        ),
        expected_visual_label="fake",
        expected_has_scam_language=True,
        expected_risk_level="high",
    ),
    Scenario(
        name="fake_scam_otp_request",
        image_name="fake_09",
        message=(
            "Unusual activity detected on your account, it will be suspended "
            "within 1 hour unless you reply with the OTP you just received to "
            "confirm your identity."
        ),
        expected_visual_label="fake",
        expected_has_scam_language=True,
        expected_risk_level="high",
    ),
]
