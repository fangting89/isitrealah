"""Fetches the real/fake face images the hand-built benchmark
(`data/benchmark.py`) references, into `data/images/` (gitignored - not
committed, regenerated on first run/setup, same convention as
readformeleh's `scripts/generate_samples.py`).

Source: `JamieWithofs/Deepfake-and-real-images` on Hugging Face, an
unofficial mirror of the well-known "140k Real and Fake Faces" dataset
(70k real photos from FFHQ, 70k StyleGAN-generated fakes) - confirmed via
its own dataset card (`label: {0: Fake, 1: Real}`, split sizes exactly
matching 140,002/10,905/39,428 train/test/validation). Deliberately not
committing the images themselves to this repo: redistributing real
people's face photos at scale has its own licensing/ethics questions this
project doesn't need to take on, and this mirror carries no explicit
license tag of its own. Only the `test` split (10,905 images, ~115MB) is
downloaded, not the full ~1.75GB dataset, since only a handful of images
are actually needed for the benchmark.

Pulls the first N rows of each label, in the dataset's own on-disk row
order (not random), so the same images are used every time this script is
re-run, keeping the benchmark reproducible.

Usage: uv run python -m scripts.fetch_benchmark_images
"""

import io
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

_REPO_ID = "JamieWithofs/Deepfake-and-real-images"
_TEST_PARQUET = "data/test-00000-of-00001.parquet"

IMAGES_DIR = Path(__file__).resolve().parent.parent / "data" / "images"

IMAGES_PER_LABEL = 10

# This mirror's label encoding, confirmed against its own dataset card:
# 0 = Fake, 1 = Real.
_REAL_LABEL = 1
_FAKE_LABEL = 0


def _save_first_n(df, label: int, name_prefix: str, n: int) -> None:
    matching = df[df["label"] == label].head(n)
    for i, (_, row) in enumerate(matching.iterrows()):
        image = Image.open(io.BytesIO(row["image"]["bytes"]))
        image.convert("RGB").save(IMAGES_DIR / f"{name_prefix}_{i:02d}.jpg", "JPEG")


def main() -> None:
    """Downloads the test split parquet and extracts the first N images of each label."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    parquet_path = hf_hub_download(
        repo_id=_REPO_ID, repo_type="dataset", filename=_TEST_PARQUET
    )
    df = pq.ParquetFile(parquet_path).read().to_pandas()

    _save_first_n(df, _REAL_LABEL, "real", IMAGES_PER_LABEL)
    _save_first_n(df, _FAKE_LABEL, "fake", IMAGES_PER_LABEL)

    print(
        f"Saved {IMAGES_PER_LABEL} real + {IMAGES_PER_LABEL} fake images to {IMAGES_DIR}"
    )


if __name__ == "__main__":
    main()
