# AI-Content & Scam-Risk Checker

**isitrealah** — Fuses a visual-authenticity signal (is this image AI-generated or
manipulated?) with a language/behavioral signal (does the accompanying
message show scam-like patterns - urgency, secrecy requests, authority
impersonation, money requests?) into one risk assessment for a screenshot
someone is unsure about. A companion to
[readformeleh](https://github.com/fangting89/readformeleh) and
[checkformeleh](https://github.com/fangting89/checkformeleh).

**Live demo:** [isitrealah.streamlit.app](https://isitrealah.streamlit.app)

See [docs/DESIGN.md](docs/DESIGN.md) for the full problem statement,
architecture, and the honest ablation results (including a finding that
didn't go the way a pitch deck would want).

## Why this, not just a deepfake classifier

A standalone deepfake detector is a well-covered, largely commoditized
problem (many pretrained models and benchmarks already exist for it).
This project's actual contribution is the fusion logic and an honest
ablation asking whether combining two signals helps over either alone -
real scams (e.g. the 2024 Arup deepfake-video-call fraud, US$25.6M)
combine synthetic media *with* social-engineering language, so checking
only one signal misses the combination. See
[docs/DESIGN.md](docs/DESIGN.md#why-not-just-a-deepfake-classifier) for
the full reasoning, and
[#how-this-differs-from-readformeleh](docs/DESIGN.md#how-this-differs-from-readformeleh-both-use-vision-but-for-different-things)
for why this isn't "readformeleh again" despite both using vision.

## How it works

```
screenshot -> visual signal (local model)  \
                                             -> fusion (deterministic rule) -> risk level + explanation
  message  -> language signal (Claude API) /
```

- **Visual** (`isitrealah/visual.py`): a pretrained image-forensics
  classifier (`prithivMLmods/Deep-Fake-Detector-v2-Model`, Apache-2.0),
  run locally - no training, no API cost.
- **Language** (`isitrealah/behavior.py`): a forced tool-use call
  (`temperature=0`, via the shared
  [lehcore](https://github.com/fangting89/lehcore) library) detecting
  scam-like patterns in the accompanying message - deliberate, credited
  reuse of readformeleh's `classify_letter` pattern, not presented as
  separately novel.
- **Fusion** (`isitrealah/fusion.py`): a fixed, inspectable point-scoring
  rule, not another LLM call - auditable by reading the code, which
  matters for a decision that tells someone whether to send money.

## Ablation results

| Metric | Result |
|---|---|
| Visual signal accuracy | 0.10 |
| Language signal accuracy | 1.00 |
| Fused policy accuracy | **0.50** (vs. 0.60 for language alone) |

Fusion underperforms language-alone on this specific benchmark, because
the pretrained visual model doesn't generalize well to this benchmark's
2019-era GAN-generated images (verified directly - a documented
cross-generator generalization gap, not a bug). Reported honestly rather
than tuned away. Full root-cause analysis and what I'd change in
[docs/DESIGN.md](docs/DESIGN.md#ablation-results-the-honest-headline).

## Design principles: AI safety and governance

The forced tool-use + `temperature=0` mechanics (shared via `lehcore`
with readformeleh and checkformeleh) and the deterministic, no-LLM-judge
eval harness reflect a broader practice: safety-critical decisions in an
LLM pipeline should be structured, evaluated, and auditable, not left to
free-text prompting. This project sits on the citizen-facing, preventive
side of the scam problem, rather than the after-the-fact investigation
side.

## Vision: one senior-protection toolkit, not three disconnected tools

isitrealah (authenticity of AI-generated/scam content), readformeleh
(comprehension of official mail), and checkformeleh (access to support
schemes) each address a different, evidenced layer of how Singapore's
seniors are vulnerable:

| Need | Status | Evidence |
|---|---|---|
| Authenticity (AI content, scams) | Built - isitrealah | 15% of scam victims now 65+, nearly doubled in a year, S$37,053 average loss ([source](https://theonlinecitizen.com/2026/05/07/seniors-aged-65-and-above-made-up-15-of-scam-victims-in-2025-losing-s-37-000-on-average)) |
| Comprehension (official mail) | Built - [readformeleh](https://github.com/fangting89/readformeleh) | Government-impersonation is seniors' top scam vector |
| Access (support schemes) | Built - [checkformeleh](https://github.com/fangting89/checkformeleh) | Schemes scattered across fragmented gov sites |
| Social connection (loneliness) | Named next module | 1 in 3 seniors feel lonely most of the time ([MOH](https://www.moh.gov.sg/newsroom/addressing-loneliness-and-psychological-distress-among-seniors-living-alone/)) |

Possible only because the forced tool-use gate mechanics underneath all
three now live in one shared, tested library
([lehcore](https://github.com/fangting89/lehcore)) rather than being
hand-copied per project - a 4th module reuses the same tested guardrail
discipline from day one, not a rewrite.

## Sovereignty

Uses the Anthropic API directly for the language signal (the visual
signal is already local/on-device). Public-safety and other regulated
deployments increasingly treat on-prem/air-gapped ("sovereign") AI as a
hard requirement. For a personal portfolio project (no real user data at
rest - uploaded images are
session-scoped temp files, never persisted), a managed API is the right
cost/speed tradeoff. A real institutional deployment would swap the
Claude API call for a locally-hosted open-weight model behind the same
`lehcore.call_structured` interface - the visual signal would need no
change at all, since it already runs fully on-device.

## Scalability & Production Path

- **Real gap**: Streamlit Community Cloud's free tier is a single
  process. A production version would be containerized and deployed the
  way I already do professionally (AWS Lambda / GCP Cloud Run), not
  rebuilt from scratch.
- **Already handled**: uploaded images use a per-session-unique temp file
  (`app.py`), not a shared fixed path, so concurrent sessions on the same
  process don't race each other. A per-session rate cap
  (`MAX_ASSESSMENTS_PER_SESSION`) bounds Claude API cost from the
  language signal.
- **Real gap**: the visual model loads into memory once per process
  (`isitrealah/visual.py`'s lazy singleton) - fine for a single demo
  instance, but a real deployment serving real concurrent traffic would
  need a dedicated inference service rather than loading the model
  in-process alongside the web app.

## Setup

```
uv sync
cp .env.example .env  # fill in ANTHROPIC_API_KEY
uv run python -m scripts.fetch_benchmark_images  # only needed to run the eval/demo examples
```

## Usage

```
uv run streamlit run app.py
```

## Running the eval

```
uv run python -m eval.run_eval
```

## Explicitly out of scope (by design, not oversight)

No video, no audio/voice-clone detection (named roadmap item), no
arbitrary URL/link fetching (a much larger, ToS-murky engineering problem
- ruled out in favor of direct screenshot upload, which matches how
people actually behave), no auth or production hosting.
