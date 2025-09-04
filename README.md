# Unified Image Analysis & Decomposition Toolkit

A single-file toolkit (`combined_pipeline.py`) that merges several small image-analysis scripts into one clean module with a handy CLI. It focuses on **chroma/HSV analysis**, **RGB statistics**, **specular/diffuse proxy computation**, **simple specular separation**, **channel-thresholding**, and **(optional) face alignment & cropping**.

---

## Features

- **Chroma maps & plots**: Compute chroma (`max(R,G,B) - min(R,G,B)`) and save histogram / column-sum plots of the HSV *S* channel for quick inspection.
- **RGB statistics**: Column-wise sums, RGB histograms, and a per-row variance readout (for a chosen row).
- **HSV/Chroma delta pipeline**: Produces quick proxies for *mixed*, *specular*, and *diffuse* “albedo”-like maps from paired images.
- **Specular separation**: Per-channel subtraction **S = SD − D**.
- **Build SD from cropped channels**: Compose an RGB “SD” image from separately cropped red/green/blue images.
- **Specular binaries**: Threshold each channel of `*_s.jpg` to obtain binary masks.
- **Face alignment & nose-centered crop (optional)**: Rotate to level the eyes, then crop a square region around the nose (requires **dlib** and a 68-landmark model).

> **Note on color order:** OpenCV uses **BGR** by default. The code converts to/from **RGB/HSV** where needed.

---

## Installation

- **Python**: 3.8+
- **Packages**:
  ```bash
  pip install opencv-python numpy matplotlib
  # Optional (face alignment)
  pip install dlib
  ```
  > `dlib` requires system dependencies; if you don’t need face alignment, you can skip it.

---

## File Conventions

Some commands expect specific filename patterns:

- **HSV/Chroma pipeline pairs**: `name_d.jpg` (D) and `name_sd.jpg` (SD)
- **Specular separation** (`S = SD − D`): uses the same `name_d.jpg` and `name_sd.jpg`
- **Build SD from crops**: `name_red_cropped.jpg`, `name_green_cropped.jpg`, `name_blue_cropped.jpg`
- **Specular binaries**: processes files ending with `s.jpg` (e.g., `name_s.jpg`)
- **Face alignment**: operates over `*.jpg`; needs `shape_predictor_68_face_landmarks.dat`

---

## Usage

All commands run through the single script:

```bash
python combined_pipeline.py <command> [options]
```

### 1) Chroma maps & S-channel plots
```bash
python combined_pipeline.py chroma --folder ./chroma
```
**Outputs per input `X.jpg`:**
- `X_chroma.jpg` – grayscale chroma image
- `X_chroma_histogram.jpg` – histogram of HSV *S* channel
- `X_chroma_sum.jpg` – S-channel column-wise sums

---

### 2) RGB statistics & histograms
```bash
python combined_pipeline.py rgbstats --folder ./t --row 30
```
**Outputs per input `X.jpg`:**
- `X.jpg_sum.jpg` – column-wise sums for R/G/B
- `X.jpg_histogram.jpg` – RGB histogram  
Prints: max per-channel values and row-variance (for `--row`).

---

### 3) HSV/Chroma delta pipeline (paired `*_d.jpg` and `*_sd.jpg`)
```bash
python combined_pipeline.py pipeline --folder ./pipeline
```
**Outputs for each pair `name_d.jpg` + `name_sd.jpg`:**
- `name_mixed_albedo.jpg` – HSV(S) of `sd`
- `name_specular_albedo.jpg` – `V(sd) − chroma(sd_RGB)/S(d)` (see code comments for details)
- `name_diffuse_albedo.jpg` – preview image where HSV(S) is set to `specular − mixed`  
Each one also saves `*_histogram.jpg` and `*_sum.jpg` plots.

---

### 4) Specular separation: `S = SD − D`
```bash
python combined_pipeline.py separate --folder ./separation --name display1
```
Looks for `display1_d*.jpg` and `display1_sd*.jpg`, then writes:
- `display1_s.jpg`
- `display1_s_histogram.jpg`, `display1_s_sum.jpg`

---

### 5) Build SD from separately cropped channels
```bash
python combined_pipeline.py build-sd --folder ./specular --name display1
```
Expects:
- `display1_red_cropped.jpg`
- `display1_green_cropped.jpg`
- `display1_blue_cropped.jpg`  
Writes:
- `display1_sd.jpg` (+ histogram & column-sum plots)

---

### 6) Binary thresholds of specular channels
```bash
python combined_pipeline.py specular-binary --folder ./specular --thresh 127
```
For each `*_s.jpg`:
- `*_binary_b.jpg`, `*_binary_g.jpg`, `*_binary_r.jpg`

---

### 7) Face alignment & nose-centered crop (optional)
```bash
python combined_pipeline.py align-faces   --folder ./faces   --predictor shape_predictor_68_face_landmarks.dat   --crop 1400
```
Writes cropped outputs into `./faces/cropped_images/`.

---

## Outputs (Quick Reference)

| Command | Main Visual Outputs | Diagnostic Outputs |
|---|---|---|
| `chroma` | `_chroma.jpg` | `_chroma_histogram.jpg`, `_chroma_sum.jpg` |
| `rgbstats` | `_sum.jpg`, `_histogram.jpg` | — |
| `pipeline` | `_mixed_albedo.jpg`, `_specular_albedo.jpg`, `_diffuse_albedo.jpg` | per-image `*_histogram.jpg`, `*_sum.jpg` |
| `separate` | `_s.jpg` | `_s_histogram.jpg`, `_s_sum.jpg` |
| `build-sd` | `_sd.jpg` | `_sd_histogram.jpg`, `_sd_sum.jpg` |
| `specular-binary` | `_binary_b.jpg`, `_binary_g.jpg`, `_binary_r.jpg` | — |
| `align-faces` | `cropped_images/*_cropped.jpg` | — |

---

## Tips & Troubleshooting

- **OpenCV color order**: Most functions read images in **BGR**. Conversions to **RGB/HSV** are applied internally where required.
- **Pairs not found**: The pipeline/separation commands require matching `*_d.jpg` and `*_sd.jpg` pairs. Make sure names align.
- **Different image sizes**: When building SD from cropped channels, the script crops to the minimum common size (H×W).
- **Matplotlib in headless env**: The code never opens windows; it only writes files (`.jpg`). This is safe on servers/terminals.
- **dlib not installed?** Face alignment will be skipped with a clear error. Install `dlib` (and its OS deps) if needed.
- **Performance**: The toolkit favors clarity and robustness. For large folders, consider downscaling or batching outside this script.

---

## License

Add your preferred license here (MIT, Apache-2.0, etc.).

## Contact

Questions or suggestions? Open an issue or contact the maintainer.
