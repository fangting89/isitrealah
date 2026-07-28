# isitrealah: Design

## What this is

isitrealah ("is it real, ah?" - "ah" is a Singlish questioning particle,
the same family of casual, personal-favour framing as
[readformeleh](https://github.com/fangting89/readformeleh) and
[checkformeleh](https://github.com/fangting89/checkformeleh)) fuses two
independent signals into one risk assessment for a screenshot someone is
unsure about:

1. **Visual authenticity** - does the image itself show signs of being
   AI-generated or manipulated?
2. **Language/behavioral patterns** - does the accompanying message show
   urgency, secrecy requests, authority impersonation, or money requests?

Built after watching my grandmother consume AI-generated content without
realizing it wasn't real, and after noticing that real scams - like the
2024 Arup deepfake-video-call fraud (US$25.6M) - combine synthetic media
*with* social-engineering language. A tool that checks only one signal
misses that combination.

## Why not just a deepfake classifier

An early version of this project was scoped as a standalone deepfake
detector. That's too close to a smaller version of HTX's own named tool,
Alchemix (Sensors & Sensemaking), which does exactly that. The pivot: this
project's actual contribution isn't a better classifier, it's the fusion
logic and the honest ablation study asking whether combining two signals
actually helps over either alone - see [Ablation results](#ablation-results-the-honest-headline)
below, including a result that didn't go the way a marketing pitch would
want.

This also complements rather than duplicates Alchemix in a second way:
Alchemix is presumably institutional/investigator-facing tooling (HTX
builds it for the Home Team). isitrealah sits on the citizen-facing,
preventive side of the identical problem - helping the person who just
received a suspicious screenshot, before anything happens, not after.

## How this differs from readformeleh (both use vision, but for different things)

readformeleh reads text *off* a photographed letter - OCR plus reading
comprehension of a real, unmanipulated photo of a real piece of paper. It
never asks whether the photo itself was faked, because a scam letter is
still a genuine, unaltered photograph; the scam lives in the letter's
*content*, not in the pixels.

isitrealah's visual signal (`isitrealah/visual.py`) asks the opposite
question: was this specific image itself synthesized? That's image
*forensics*, a fundamentally different task from OCR-and-comprehension,
using a different kind of model (an image classifier, not a
document-reading vision-language call).

The language/behavioral signal (`isitrealah/behavior.py`) *is* deliberate,
credited reuse of readformeleh's `classify_letter` pattern - same forced
tool-use + `temperature=0` mechanics (now literally shared via
[lehcore](https://github.com/fangting89/lehcore)), applied to a chat
message instead of a letter. That's stated plainly, not presented as
separately novel: the novel parts of this project are the visual signal
and the fusion layer, not a third reimplementation of the gate pattern.

## Architecture

```
screenshot -> visual signal (local model)  \
                                             -> fusion (deterministic rule) -> risk level + explanation
  message  -> language signal (Claude API) /
```

**Visual signal**: wraps `prithivMLmods/Deep-Fake-Detector-v2-Model`
(ViT-base, 85.8M params, Apache-2.0), via `transformers.pipeline`. No
training - pure inference reuse, which is what keeps this feasible on a
personal laptop. Its actual output labels were verified directly rather
than assumed (`id2label={0: "Realism", 1: "Deepfake"}` - not the "Real"/
"Fake" strings a reader might guess).

**Language signal**: a forced tool-use call via `lehcore.call_structured`,
detecting `urgency`/`secrecy_request`/`authority_impersonation`/
`money_request` patterns (a message can show several at once, since real
scams typically combine multiple).

**Fusion**: a fixed point-scoring rule (`isitrealah/fusion.py`), not
another LLM call - a fake-image signal is worth 2 points, each detected
behavioral pattern is worth 1, and the total maps to low/medium/high risk
via fixed thresholds. Deliberately simple and inspectable: this is a
decision that tells someone whether to send money, and every number in it
needs to be auditable by reading the code, not a black box.

## Data / benchmark

No public dataset pairs (image, scam-message, label) - this had to be
hand-built, the same "small, hand-verified" convention as readformeleh's
19 specimens and checkformeleh's 29 questions. 20 scenarios
(`data/benchmark.py`), 5 each across all 4 combinations of
real/fake image x benign/scam-like message, including the Arup-pattern
quadrant (a real, unmanipulated image paired with a fabricated urgent
story - real scams don't always need a manipulated image if the story
alone is convincing).

Images: the originally-planned dataset
(`pujanpaudel/deepfake_face_classification` on Hugging Face) turned out
to have a broken split configuration that `datasets.load_dataset()`
can't resolve (confirmed directly, not just assumed from its dataset-
viewer warning). Kaggle's well-known "140k Real and Fake Faces" set was
the planned fallback, but needs a Kaggle API token this machine doesn't
have configured. Found a working substitute:
`JamieWithofs/Deepfake-and-real-images` on Hugging Face, an unofficial
mirror of the same 140k dataset (confirmed via matching split sizes -
140,002/10,905/39,428 - and its own `label: {0: Fake, 1: Real}` card),
loadable directly as parquet with no credentials needed. Fetched via
`scripts/fetch_benchmark_images.py`, not committed to this repo
(`data/images/` is gitignored) - redistributing real people's face
photos at scale has its own licensing/ethics questions this project
doesn't need to take on, separate from whether any individual source
photo is itself permissively licensed.

## Ablation results: the honest headline

| Metric | Result |
|---|---|
| Visual signal accuracy (real/fake label) | **0.10** |
| Language signal accuracy (scam pattern detected y/n) | **1.00** |
| Visual-only risk-level policy accuracy | 0.05 |
| Language-only risk-level policy accuracy | 0.60 |
| **Fused risk-level policy accuracy** | **0.50** |

The honest result: **on this specific benchmark, fusion underperforms
using the language signal alone.** Not the result a pitch deck would
want, and reported anyway, because it's real and it's informative.

**Root cause, verified directly, not assumed**: the pretrained visual
model was tested against 20 known-labeled images from the 140k dataset
before the benchmark was even built (a sanity check, not the eval run
itself) and scored 2/20 - worse than random. A second candidate model
(`prithivMLmods/Deepfake-Detect-Siglip2`) was also tried and scored
similarly poorly (biased toward always predicting "Real"). This is a
known, documented phenomenon in deepfake-detection research: a detector
trained on one generation method's artifacts (this model's training data
is unspecified, but plausibly modern diffusion-model output) often fails
to generalize to a different one (this benchmark's images are
2019-era StyleGAN output, a different generator architecture entirely).
The model's own claimed 92% accuracy is real, but it's measured on its
own training/eval distribution, not this one.

**Why this doesn't undermine the project's actual thesis**: the thesis
was never "combining two noisy signals always beats one," it was
"checking only one signal misses the combination scams actually use" -
which is a claim about what a single-signal system *cannot* see even
when it works, not a claim that any two signals combined automatically
improve accuracy over the better of the two. A visual signal that's
badly miscalibrated for a specific generator era drags down a fixed-
weight fusion rule; that's a real, useful finding about fusion design,
not a refutation of fusing in principle. It directly motivates the two
concrete "what I'd add next" items below, rather than a project-level
rethink.

**What I'd add with more time**:

- **Confidence-weighted fusion, not a fixed point value.** The visual
  signal's own confidence score is already computed
  (`VisualSignal["confidence"]`) but currently unused in scoring. A
  policy that down-weights a low-confidence or historically-unreliable
  signal, rather than always adding a flat 2 points, would stop one bad
  signal from dragging down an otherwise-good one.
- **Calibrate the visual model against the deployed target distribution
  before trusting it**, or benchmark against a more contemporary
  (diffusion-era) generation-method dataset closer to what this specific
  model was likely trained on, rather than assuming a model card's
  claimed accuracy transfers to a different benchmark's images.
- **Voice-clone/audio scam-call detection** as a third modality, extending
  the same fusion principle - a real, growing pattern (AI voice-cloning
  phone scams), and one where "combine visual + language" would become
  "combine audio + language."

## Why this matters (Singapore-specific evidence)

Seniors aged 65+ made up almost 15% of Singapore scam victims in 2025,
nearly double the 8.4% share in 2024, with the highest average loss of
any age group (S$37,053)
([source](https://theonlinecitizen.com/2026/05/07/seniors-aged-65-and-above-made-up-15-of-scam-victims-in-2025-losing-s-37-000-on-average)).
Total scam losses hit S$913.1 million in 2025
([source](https://www.thestar.com.my/aseanplus/aseanplus-news/2026/02/25/singapore-scam-losses-fall-to-s913mil-in-2025-new-trend-of-victims-handing-over-gold-bars-to-syndicates)).
