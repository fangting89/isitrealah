# isitrealah: CLAUDE.md

Spec lives in `docs/DESIGN.md`. Read it first for architecture and design
rationale. This file states hard invariants a future change must preserve,
plus quick reference.

## Hard invariants (do not weaken without explicit discussion)

1. **No content persistence.** Uploaded images are written to a
   session-scoped temp file (`app.py`) and never logged or persisted
   elsewhere. Message text is never logged verbatim.
2. **`behavior.assess_message` runs at `temperature=0`**, via
   `lehcore.call_structured`, which forces this - do not add a path that
   calls the Anthropic API for this decision outside that helper.
3. **The fusion score (`isitrealah/fusion.py`) is a fixed, deterministic
   rule, not another LLM call.** Every risk level must be explainable by
   inspecting `FAKE_IMAGE_POINTS`/`PATTERN_POINTS`/the risk thresholds -
   this is a decision that tells someone whether to send money, and it
   needs to be auditable, not a black box.
4. **The visual signal's known generalization gap is documented, not
   hidden.** `eval/results/latest.json` and the README report the real
   measured accuracy (currently ~10% on this project's specific
   benchmark, a cross-generator generalization failure, not a bug) - do
   not quietly swap in numbers from the model's own claimed benchmark
   instead of this project's actual measured results.
5. **`behavior.py`'s categories/prompt are deliberately credited as reuse
   of readformeleh's `classify_letter` pattern** (see `behavior.py`'s
   module docstring) - keep that attribution when editing it, this
   project's actual novel contribution is `visual.py` and the fusion
   layer, not the gate mechanics.

## v1 scope

Single-image input (a screenshot, not separate image+text fields) plus
optional accompanying message text. No video, no audio/voice-clone
detection (named roadmap item, not v1). No arbitrary URL/link fetching
(ruled out as a much larger, ToS-murky engineering problem, see
`docs/DESIGN.md`).

## Running the eval harness

```
uv run python -m scripts.fetch_benchmark_images   # regenerate data/images/ (gitignored)
uv run python -m eval.run_eval                    # scores the ablation, writes eval/results/latest.json
```

The benchmark (20 scenarios) and its ground truth live in
`data/benchmark.py`, the single source of truth.
