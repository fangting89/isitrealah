# data/images/

Gitignored - not committed. Regenerate with:

```
uv run python -m scripts.fetch_benchmark_images
```

These are real photographs (from FFHQ) and StyleGAN-generated faces
(from the "140k Real and Fake Faces" dataset, mirrored on Hugging Face as
`JamieWithofs/Deepfake-and-real-images`), fetched by fixed, deterministic
index so the benchmark in `data/benchmark.py` always references the same
images. Kept out of this repo deliberately: redistributing real people's
face photos at scale carries its own licensing/ethics questions this
project doesn't need to take on, separate from whether any individual
photo is itself permissively licensed.
