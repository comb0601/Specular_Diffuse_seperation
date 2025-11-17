# Specular-Diffuse Separation Toolkit

<div align="center">

**A comprehensive image analysis and decomposition toolkit for separating specular and diffuse reflection components**

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![OpenCV](https://img.shields.io/badge/opencv-4.0+-green.svg)](https://opencv.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

[Features](#features) • [Installation](#installation) • [Quick Start](#quick-start) • [Documentation](#documentation) • [Examples](#examples)

</div>

---

## Overview

This toolkit provides a unified solution for analyzing and decomposing images into their **specular** (shiny/reflective) and **diffuse** (matte) components. This separation is crucial in computer vision, graphics, and image processing applications where understanding surface properties matters.

### What is Specular-Diffuse Separation?

When light hits a surface, it reflects in two ways:
- **Diffuse reflection**: Light scatters in many directions, giving objects their color and matte appearance
- **Specular reflection**: Light reflects in a mirror-like fashion, creating highlights and shiny spots

This toolkit helps you separate these components from photographs, enabling:
- Material analysis and classification
- Enhanced image editing and retouching
- 3D reconstruction and rendering
- Computational photography applications
- Surface property estimation

---

## Features

### Core Capabilities

- **Specular-Diffuse Decomposition** - Separate images into specular and diffuse components using advanced algorithms
- **Chroma Analysis** - Compute and visualize chroma maps with HSV channel analysis
- **RGB Statistics** - Generate detailed per-channel statistics, histograms, and variance analysis
- **Binary Masking** - Create channel-wise binary masks for specular regions
- **Multi-Channel Processing** - Build composite images from separately processed color channels
- **Face Alignment** (Optional) - Automatically align and crop faces using dlib landmarks

### Visualization Tools

All operations include comprehensive visualization outputs:
- Column-wise intensity summation plots
- Per-channel RGB/HSV histograms
- Chroma distribution analysis
- Binary threshold masks
- Intermediate processing steps

---

## Installation

### Requirements

- **Python**: 3.8 or higher
- **Operating System**: Linux, macOS, or Windows

### Basic Installation

```bash
# Clone the repository
git clone https://github.com/comb0601/Specular_Diffuse_seperation.git
cd Specular_Diffuse_seperation

# Install core dependencies
pip install opencv-python numpy matplotlib
```

### Optional Dependencies

For face alignment features:

```bash
# Install dlib (requires CMake and C++ compiler)
pip install dlib

# Download the 68-point facial landmark predictor
wget http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
bunzip2 shape_predictor_68_face_landmarks.dat.bz2
```

**Note**: `dlib` installation requires system-level dependencies (CMake, C++ compiler). See [dlib installation guide](http://dlib.net/compile.html) for platform-specific instructions.

---

## Quick Start

### Basic Usage

All operations are performed through the unified `main.py` script:

```bash
python main.py <command> [options]
```

### Example Workflow

```bash
# 1. Analyze chroma in your images
python main.py chroma --folder ./my_images

# 2. Separate specular and diffuse components
python main.py separate --folder ./my_images --name photo1

# 3. Generate binary masks for specular regions
python main.py specular-binary --folder ./my_images --thresh 127
```

---

## Documentation

### File Naming Conventions

The toolkit expects specific naming patterns for paired operations:

| Operation | Required Files | Pattern |
|-----------|---------------|---------|
| Pipeline/Separation | Diffuse image | `name_d.jpg` |
| Pipeline/Separation | Specular+Diffuse image | `name_sd.jpg` |
| Build SD | Red channel | `name_red_cropped.jpg` |
| Build SD | Green channel | `name_green_cropped.jpg` |
| Build SD | Blue channel | `name_blue_cropped.jpg` |
| Binary masking | Specular image | `name_s.jpg` |

### Commands Reference

#### 1. Chroma Analysis

Compute chroma maps and HSV saturation channel statistics.

```bash
python main.py chroma --folder <path>
```

**Outputs per input image `X.jpg`:**
- `X_chroma.jpg` - Grayscale chroma intensity map
- `X_chroma_histogram.jpg` - HSV S-channel histogram
- `X_chroma_sum.jpg` - Column-wise S-channel summation plot

**What it does**: Chroma is computed as `max(R,G,B) - min(R,G,B)`, representing color intensity independent of brightness.

---

#### 2. RGB Statistics

Generate comprehensive RGB channel analysis and statistics.

```bash
python main.py rgbstats --folder <path> --row <row_number>
```

**Parameters:**
- `--folder`: Directory containing images
- `--row`: (Optional) Specific row number for variance analysis

**Outputs per input image `X.jpg`:**
- `X.jpg_sum.jpg` - Per-channel column-wise summation
- `X.jpg_histogram.jpg` - RGB channel histograms
- Console output: Maximum values per channel, row variance

---

#### 3. HSV/Chroma Delta Pipeline

Process paired images to extract specular and diffuse albedo proxies.

```bash
python main.py pipeline --folder <path>
```

**Required files**: Pairs of `name_d.jpg` (diffuse) and `name_sd.jpg` (specular+diffuse)

**Outputs per pair:**
- `name_mixed_albedo.jpg` - HSV saturation of SD image
- `name_specular_albedo.jpg` - Specular component estimate
- `name_diffuse_albedo.jpg` - Diffuse component estimate
- Histogram and sum plots for each output

**Algorithm**: Uses HSV color space transformations and chroma differencing to estimate surface reflectance properties.

---

#### 4. Specular Separation

Separate specular component using per-channel subtraction: **S = SD - D**

```bash
python main.py separate --folder <path> --name <basename>
```

**Example:**
```bash
python main.py separate --folder ./images --name display1
```

Looks for `display1_d*.jpg` and `display1_sd*.jpg`, produces:
- `display1_s.jpg` - Isolated specular component
- `display1_s_histogram.jpg`
- `display1_s_sum.jpg`

---

#### 5. Build SD from Separate Channels

Reconstruct an SD image from individually processed color channels.

```bash
python main.py build-sd --folder <path> --name <basename>
```

**Required files:**
- `basename_red_cropped.jpg`
- `basename_green_cropped.jpg`
- `basename_blue_cropped.jpg`

**Outputs:**
- `basename_sd.jpg` - Reconstructed RGB image
- Histogram and sum plots

**Note**: Images are automatically cropped to minimum common dimensions.

---

#### 6. Specular Binary Masks

Create binary threshold masks for each color channel of specular images.

```bash
python main.py specular-binary --folder <path> --thresh <threshold>
```

**Parameters:**
- `--folder`: Directory containing `*_s.jpg` files
- `--thresh`: Threshold value (0-255, default: 127)

**Outputs per `*_s.jpg`:**
- `*_binary_r.jpg` - Red channel binary mask
- `*_binary_g.jpg` - Green channel binary mask
- `*_binary_b.jpg` - Blue channel binary mask

---

#### 7. Face Alignment & Cropping

Automatically detect faces, align based on eye positions, and crop around nose landmark.

```bash
python main.py align-faces \
  --folder <path> \
  --predictor <path_to_predictor.dat> \
  --crop <size>
```

**Parameters:**
- `--folder`: Directory containing face images
- `--predictor`: Path to dlib's 68-point landmark model
- `--crop`: Output crop size (square dimensions)

**Outputs:**
- `cropped_images/*_cropped.jpg` - Aligned and cropped faces

**Requirements**: Requires `dlib` and the shape predictor model file.

---

## Examples

### Complete Processing Pipeline

```bash
# Organize your images in folders
mkdir -p ./experiment/{input,diffuse,specular_diffuse}

# Place your diffuse images as *_d.jpg
# Place your specular+diffuse images as *_sd.jpg

# Run the full pipeline
python main.py pipeline --folder ./experiment

# Separate specular components
python main.py separate --folder ./experiment --name sample1

# Create binary masks for analysis
python main.py specular-binary --folder ./experiment --thresh 100

# Analyze RGB statistics
python main.py rgbstats --folder ./experiment --row 50
```

### Working with Channel-Separated Images

```bash
# If you have separate R, G, B processed channels
python main.py build-sd --folder ./channels --name object1

# This combines:
#   object1_red_cropped.jpg
#   object1_green_cropped.jpg
#   object1_blue_cropped.jpg
# Into: object1_sd.jpg
```

---

## Output Reference

| Command | Main Outputs | Diagnostic Plots |
|---------|-------------|------------------|
| `chroma` | `_chroma.jpg` | `_chroma_histogram.jpg`, `_chroma_sum.jpg` |
| `rgbstats` | — | `_sum.jpg`, `_histogram.jpg` |
| `pipeline` | `_mixed_albedo.jpg`, `_specular_albedo.jpg`, `_diffuse_albedo.jpg` | Per-output histograms and sums |
| `separate` | `_s.jpg` | `_s_histogram.jpg`, `_s_sum.jpg` |
| `build-sd` | `_sd.jpg` | `_sd_histogram.jpg`, `_sd_sum.jpg` |
| `specular-binary` | `_binary_r.jpg`, `_binary_g.jpg`, `_binary_b.jpg` | — |
| `align-faces` | `cropped_images/*_cropped.jpg` | — |

---

## Project Structure

```
Specular_Diffuse_seperation/
├── main.py              # Unified toolkit script
├── README.md           # This file
├── data/               # Sample data and outputs
│   ├── display1_*.jpg
│   ├── display2_*.jpg
│   └── ...
└── .git/               # Git repository
```

---

## Tips & Best Practices

### Image Preparation

1. **Consistent Lighting**: For best separation results, ensure consistent lighting between D and SD image pairs
2. **Image Alignment**: D and SD pairs should be perfectly aligned (same camera position)
3. **Format Support**: The toolkit primarily works with JPEG images; other formats may work but are untested
4. **Resolution**: No strict limits, but larger images will take longer to process

### Common Issues

**Q: "Pairs not found" error**
A: Ensure your files follow naming conventions: `name_d.jpg` and `name_sd.jpg` with exact basename match.

**Q: "Dimension mismatch" warnings**
A: When building SD from channels, images are auto-cropped to minimum size. Ensure your channels have similar dimensions.

**Q: Matplotlib errors in headless environment**
A: The toolkit only saves files (never opens windows). Set `MPLBACKEND=Agg` if needed: `export MPLBACKEND=Agg`

**Q: dlib installation fails**
A: dlib requires CMake and a C++ compiler. Face alignment is optional - skip if not needed.

### Performance Optimization

- **Batch Processing**: Process multiple images in one folder for efficiency
- **Downsampling**: Consider downscaling very large images (>4K) before processing
- **Memory**: Pipeline operations load images fully into memory; ensure sufficient RAM for large datasets

---

## Technical Details

### Color Space Handling

**Important**: OpenCV loads images in **BGR** format by default. This toolkit:
- Converts to **RGB** for chroma calculations and channel operations
- Uses **HSV** color space for saturation and value analysis
- All conversions are handled internally and automatically

### Algorithms

- **Chroma Computation**: `C = max(R,G,B) - min(R,G,B)`
- **Specular Separation**: Per-channel subtraction with clipping: `S = clip(SD - D, 0, 255)`
- **Binary Masking**: Simple thresholding: `binary = (channel > threshold) * 255`
- **Face Alignment**: dlib 68-point facial landmarks with eye-based rotation and nose-centered cropping

---

## Contributing

Contributions are welcome! Here's how you can help:

1. **Report Bugs**: Open an issue describing the problem and steps to reproduce
2. **Suggest Features**: Propose new functionality via issues
3. **Submit PRs**: Fork, create a feature branch, and submit a pull request
4. **Improve Docs**: Help make this README and code comments better

### Development Setup

```bash
git clone https://github.com/comb0601/Specular_Diffuse_seperation.git
cd Specular_Diffuse_seperation

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install opencv-python numpy matplotlib
```

---

## License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## Acknowledgments

- Built with [OpenCV](https://opencv.org/) for image processing
- [dlib](http://dlib.net/) for facial landmark detection
- [NumPy](https://numpy.org/) for numerical operations
- [Matplotlib](https://matplotlib.org/) for visualization

---

## Citation

If you use this toolkit in your research, please cite:

```bibtex
@software{specular_diffuse_separation,
  author = {Your Name},
  title = {Specular-Diffuse Separation Toolkit},
  year = {2024},
  url = {https://github.com/comb0601/Specular_Diffuse_seperation}
}
```

---

## Support

- **Issues**: [GitHub Issues](https://github.com/comb0601/Specular_Diffuse_seperation/issues)
- **Discussions**: [GitHub Discussions](https://github.com/comb0601/Specular_Diffuse_seperation/discussions)

---

<div align="center">

**Made with ❤️ for the computer vision community**

[⬆ Back to Top](#specular-diffuse-separation-toolkit)

</div>
