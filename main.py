#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified Image Analysis & Decomposition Toolkit
==============================================

This single-file toolkit merges several small scripts into one
well-structured module with functions and a simple CLI.

Covered operations (consolidated from your originals):
- Chroma computation + histogram/column-sum plots (from chroma.py)
- RGB per-channel summaries, histograms, and row variance (from graph.py)
- Pipeline: compute "mixed/specular/diffuse albedo" proxies via HSV/chroma
  deltas, with saved plots (from pipeline.py)
- Face alignment & crop around nose using dlib (from pre.py)
- Specular separation by per-channel subtraction SD - D (from separation.py)
- Binary thresholding of specular images per channel (from specular.py)
- Build SD image from three separately cropped R/G/B images (from specular helper)

Notes:
- This file prefers robust handling (vectorized ops, clipping, save guards).
- All plots are saved to disk as PNG/JPG; no display windows are used.
- OpenCV loads images as BGR; we explicitly convert to RGB/HSV when needed.

Usage Examples
--------------
# 1) Chroma maps for a folder, with per-image hist/sum plots
python combined_pipeline.py chroma --folder ./chroma

# 2) RGB stats for a folder
python combined_pipeline.py rgbstats --folder ./t --row 30

# 3) Build SD from 3 cropped images: display1_red_cropped.jpg, ..._green..., ..._blue...
python combined_pipeline.py build-sd --folder ./specular --name display1

# 4) Per-channel specular subtraction image S = SD - D
python combined_pipeline.py separate --folder ./separation --name display1

# 5) Binary thresholds of channels for files ending with 's.jpg' in a folder
python combined_pipeline.py specular-binary --folder ./specular

# 6) HSV-Chroma delta pipeline to get mixed/specular/diffuse albedo proxies
python combined_pipeline.py pipeline --folder ./pipeline

# 7) Face alignment & crop using dlib 68 landmarks
python combined_pipeline.py align-faces --folder ./ --predictor shape_predictor_68_face_landmarks.dat --crop 1400

Dependencies
------------
- Python 3.8+
- opencv-python, numpy, matplotlib
- (optional) dlib for face alignment; requires pretrained predictor file

Author: Combined and commented by ChatGPT for your project
"""

import os
import sys
import cv2
import math
import glob
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional

# ----------------------------
# Utils
# ----------------------------

def ensure_dir(path: str):
    """Create directory if it doesn't exist."""
    os.makedirs(path, exist_ok=True)

def save_histogram(image: np.ndarray, out_path: str, title: str = "Histogram"):
    """
    Save a grayscale histogram of an image.
    If image has 3 channels, it will be converted to grayscale.
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    hist = np.histogram(gray.ravel(), bins=256, range=(0, 256))[0]
    plt.figure()
    plt.plot(hist, label="hist")
    plt.title(title)
    plt.xlabel("Pixel Value")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def save_column_sum_plot(image: np.ndarray, out_path: str, title: str = "Sum Across Columns"):
    """
    Save a plot of column-wise sums. For BGR images, sum grayscale.
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    col_sum = np.sum(gray, axis=0)
    x = np.arange(len(col_sum))
    plt.figure()
    plt.plot(x, col_sum, label='Sum')
    plt.title(title)
    plt.xlabel('Image Column')
    plt.ylabel('Sum')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

# ----------------------------
# 1) Chroma (from chroma.py)
# ----------------------------

def compute_chroma_from_rgb(im_rgb: np.ndarray) -> np.ndarray:
    """
    Compute chroma as max(R,G,B) - min(R,G,B) for each pixel.

    Parameters
    ----------
    im_rgb : np.ndarray (H, W, 3) in RGB order

    Returns
    -------
    np.ndarray (H, W) chroma map
    """
    # Vectorized: max-min across channel axis
    cmax = im_rgb.max(axis=2).astype(np.float32)
    cmin = im_rgb.min(axis=2).astype(np.float32)
    return cmax - cmin

def run_chroma_folder(folder_path: str):
    """
    For each *.jpg in folder:
      - compute chroma (from RGB)
      - save chroma image
      - save histogram and column-sum plots of S channel (HSV) for reference
    """
    for filename in os.listdir(folder_path):
        if not filename.lower().endswith(".jpg"):
            continue
        in_path = os.path.join(folder_path, filename)
        bgr = cv2.imread(in_path)
        if bgr is None:
            print(f"[WARN] Cannot read: {in_path}")
            continue

        # Chroma on RGB
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        chroma = compute_chroma_from_rgb(rgb)

        # Save chroma image (scale to 0..255 if float)
        chroma_img = np.clip(chroma, 0, 255).astype(np.uint8)
        out_chroma = os.path.join(folder_path, f"{os.path.splitext(filename)[0]}_chroma.jpg")
        cv2.imwrite(out_chroma, chroma_img)

        # As in original: also compute HSV's S channel histogram & its column sums
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        s_channel = hsv[:, :, 1]

        # Histogram of S
        plt.figure()
        hist = cv2.calcHist([s_channel], [0], None, [256], [0, 256])
        plt.plot(hist, label='chroma (HSV S)')
        plt.title('Chroma (S channel) Histogram')
        plt.xlabel('Chroma Intensity')
        plt.ylabel('Frequency')
        plt.legend()
        plt.tight_layout()
        out_hist = os.path.join(folder_path, f"{os.path.splitext(filename)[0]}_chroma_histogram.jpg")
        plt.savefig(out_hist)
        plt.close()

        # Sum across columns of S
        hsv_sum = np.sum(s_channel, axis=0)
        x = np.arange(len(hsv_sum))
        plt.figure()
        plt.plot(x, hsv_sum, label='Sum')
        plt.title('Sum Across Columns (S channel)')
        plt.xlabel('Image Column')
        plt.ylabel('Sum')
        plt.legend()
        plt.tight_layout()
        out_sum = os.path.join(folder_path, f"{os.path.splitext(filename)[0]}_chroma_sum.jpg")
        plt.savefig(out_sum)
        plt.close()

        print(f"[OK] Chroma outputs for {filename} -> {out_chroma}, {out_hist}, {out_sum}")

# ----------------------------
# 2) RGB channel summaries (from graph.py)
# ----------------------------

def rgb_channel_summaries(folder_path: str, row_index: int = 30):
    """
    For each *.jpg in folder:
      - Plot column-wise sums per channel (R/G/B)
      - Compute variance of a selected row per channel
      - Save RGB histogram
      - Print max values and variances
    """
    for filename in os.listdir(folder_path):
        if not filename.lower().endswith(".jpg"):
            continue

        image_path = os.path.join(folder_path, filename)
        img = cv2.imread(image_path)
        if img is None:
            print(f"[WARN] Cannot read: {image_path}")
            continue

        # Column sums per channel
        b_sum = np.sum(img[:, :, 0], axis=0)
        g_sum = np.sum(img[:, :, 1], axis=0)
        r_sum = np.sum(img[:, :, 2], axis=0)
        x = np.arange(len(r_sum))

        plt.figure()
        plt.plot(x, r_sum, label='Red', color='red')
        plt.plot(x, g_sum, label='Green', color='green')
        plt.plot(x, b_sum, label='Blue', color='blue')
        plt.title('Sum Across Columns')
        plt.xlabel('Image Column')
        plt.ylabel('Sum')
        plt.legend()
        plt.tight_layout()
        out_sum = image_path + '_sum.jpg'
        plt.savefig(out_sum)
        plt.close()

        # Row variance per channel (selected row)
        row_index_clamped = max(0, min(img.shape[0]-1, row_index))
        row = img[row_index_clamped, :]
        r_var = np.var(row[:, 2])
        g_var = np.var(row[:, 1])
        b_var = np.var(row[:, 0])

        # Max values
        r_max = float(np.max(img[:, :, 2]))
        g_max = float(np.max(img[:, :, 1]))
        b_max = float(np.max(img[:, :, 0]))

        # RGB histogram
        plt.figure()
        hist_r = cv2.calcHist([img], [2], None, [256], [0, 256])
        hist_g = cv2.calcHist([img], [1], None, [256], [0, 256])
        hist_b = cv2.calcHist([img], [0], None, [256], [0, 256])
        plt.plot(hist_r, label='Red', color='red')
        plt.plot(hist_g, label='Green', color='green')
        plt.plot(hist_b, label='Blue', color='blue')
        plt.title('RGB Histogram')
        plt.xlabel('Pixel Value')
        plt.ylabel('Frequency')
        plt.legend()
        plt.tight_layout()
        out_hist = image_path + '_histogram.jpg'
        plt.savefig(out_hist)
        plt.close()

        print(f"[OK] {filename}: R_max={r_max:.1f} G_max={g_max:.1f} B_max={b_max:.1f} "
              f"| Var(row={row_index_clamped}) R={r_var:.2f} G={g_var:.2f} B={b_var:.2f} "
              f"-> {out_sum}, {out_hist}")

# ----------------------------
# 3) Pipeline: HSV/Chroma delta (from pipeline.py)
# ----------------------------

def compute_chroma_from_bgr(bgr: np.ndarray) -> np.ndarray:
    """Wrapper that converts BGR to RGB before computing chroma."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return compute_chroma_from_rgb(rgb)

def compute_delta(hsv_grad: np.ndarray, hsv_comp: np.ndarray) -> np.ndarray:
    """
    Reproduction of original "delta" logic:

    delta = V_grad - (chroma(grad_rgb) / S_comp)

    Where:
    - hsv_grad[..., 2] is used as V (value) of "grad"
    - hsv_comp[..., 1] is used as S (saturation) of "comp"
    """
    V_g = hsv_grad[..., 2].astype(np.float32)
    S_c = hsv_comp[..., 1].astype(np.float32)

    # chroma from the gradient image (need RGB for true chroma; original passed HSV)
    # In the original script, computeChroma was applied to whatever array was fed.
    # Here we convert HSV back to BGR then to RGB to be faithful but safer.
    grad_bgr = cv2.cvtColor(hsv_grad, cv2.COLOR_HSV2BGR)
    C_g = compute_chroma_from_bgr(grad_bgr).astype(np.float32)

    # Avoid division by zero
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.divide(C_g, S_c, out=np.zeros_like(C_g), where=S_c != 0)

    delta = V_g - ratio
    return delta

def run_pipeline_folder(folder_path: str):
    """
    For a folder containing paired files "*_d.jpg" and "*_sd.jpg":

    - mixed_albedo := S channel of sd (HSV[:, :, 1])
    - specular_albedo := compute_delta(hsv_sd, hsv_d)
    - diffuse_albedo := specular_albedo - mixed_albedo (per original code)
    - Save histogram and column-sum plots for each output
    """
    # We'll index files by prefix (filename without suffixes)
    files = sorted([f for f in os.listdir(folder_path) if f.lower().endswith('.jpg')])
    # naive pairing based on the original control flow
    seen = {}

    def save_graphs(img: np.ndarray, out_prefix: str):
        save_histogram(img, out_prefix + "_histogram.jpg", title="Histogram")
        save_column_sum_plot(img, out_prefix + "_sum.jpg", title="Sum Across Columns")

    for f in files:
        in_path = os.path.join(folder_path, f)
        if f.endswith('_d.jpg'):
            d_bgr = cv2.imread(in_path)
            if d_bgr is None:
                print(f"[WARN] Cannot read: {in_path}")
                continue
            seen.setdefault(f[:-6], {})['d'] = d_bgr

        elif f.endswith('_sd.jpg'):
            sd_bgr = cv2.imread(in_path)
            if sd_bgr is None:
                print(f"[WARN] Cannot read: {in_path}")
                continue

            hsv_sd = cv2.cvtColor(sd_bgr, cv2.COLOR_BGR2HSV)
            mixed_albedo = hsv_sd[:, :, 1]  # S channel
            mix_out = os.path.join(folder_path, f[:-7] + "_mixed_albedo.jpg")
            cv2.imwrite(mix_out, mixed_albedo)

            save_graphs(mixed_albedo, os.path.join(folder_path, f[:-7] + "_mixed_albedo"))

            seen.setdefault(f[:-6], {})['sd'] = sd_bgr

        # If both exist for a given prefix, compute the rest
        prefix = f[:-6] if f.endswith('_d.jpg') else f[:-7] if f.endswith('_sd.jpg') else None
        if prefix and all(k in seen[prefix] for k in ('d', 'sd')):
            d_bgr = seen[prefix]['d']
            sd_bgr = seen[prefix]['sd']

            hsv_d = cv2.cvtColor(d_bgr, cv2.COLOR_BGR2HSV)
            hsv_sd = cv2.cvtColor(sd_bgr, cv2.COLOR_BGR2HSV)

            specular_albedo = compute_delta(hsv_sd, hsv_d)
            specular_albedo_u8 = np.clip(specular_albedo, 0, 255).astype(np.uint8)
            spec_out = os.path.join(folder_path, prefix + "_specular_albedo.jpg")
            cv2.imwrite(spec_out, specular_albedo_u8)
            save_graphs(specular_albedo_u8, os.path.join(folder_path, prefix + "_specular_albedo"))

            mixed_albedo = hsv_sd[:, :, 1].astype(np.float32)
            diffuse_albedo = specular_albedo - mixed_albedo
            # For preview, place result into S channel of sd (as original did)
            hsv_diffuse = hsv_sd.copy().astype(np.float32)
            hsv_diffuse[:, :, 1] = np.clip(diffuse_albedo, 0, 255)
            # Save as HSV->BGR so it looks like an image
            diffuse_bgr = cv2.cvtColor(hsv_diffuse.astype(np.uint8), cv2.COLOR_HSV2BGR)
            diff_out = os.path.join(folder_path, prefix + "_diffuse_albedo.jpg")
            cv2.imwrite(diff_out, diffuse_bgr)
            save_graphs(diffuse_bgr, os.path.join(folder_path, prefix + "_diffuse_albedo"))

            # Clear pair
            del seen[prefix]

            print(f"[OK] Pipeline outputs for prefix '{prefix}':\n"
                  f"     {mix_out}\n     {spec_out}\n     {diff_out}")

# ----------------------------
# 4) Face alignment & crop (from pre.py)
# ----------------------------

def align_faces_in_folder(folder_path: str, predictor_path: str, crop: int = 1400):
    """
    Align faces by rotating so that the eyes are horizontal, then crop
    a square region centered at the average nose position.

    Parameters
    ----------
    folder_path : str
        Folder containing *.jpg files to process.
    predictor_path : str
        Path to dlib's 68-point predictor ('shape_predictor_68_face_landmarks.dat').
    crop : int
        Side length of the square crop centered at the nose.
    """
    try:
        import dlib
    except Exception as e:
        print("[ERROR] dlib is required for face alignment. Install dlib and try again.")
        return

    if not os.path.isfile(predictor_path):
        print(f"[ERROR] Predictor not found: {predictor_path}")
        return

    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(predictor_path)

    out_dir = os.path.join(folder_path, "cropped_images")
    ensure_dir(out_dir)

    for filename in os.listdir(folder_path):
        if not filename.lower().endswith(".jpg"):
            continue
        in_path = os.path.join(folder_path, filename)
        img = cv2.imread(in_path)
        if img is None:
            print(f"[WARN] Cannot read: {in_path}")
            continue

        faces = detector(img, 1)
        if len(faces) == 0:
            print(f"[INFO] No face found: {filename}")
            continue

        face = faces[0]
        landmarks = predictor(img, face)

        # Eye centers
        left_eye_pts = np.array([(landmarks.part(i).x, landmarks.part(i).y) for i in range(36, 42)])
        right_eye_pts = np.array([(landmarks.part(i).x, landmarks.part(i).y) for i in range(42, 48)])
        left_eye_center = left_eye_pts.mean(axis=0)
        right_eye_center = right_eye_pts.mean(axis=0)

        # Rotation angle to make eyes horizontal
        dy = right_eye_center[1] - left_eye_center[1]
        dx = right_eye_center[0] - left_eye_center[0]
        angle = math.degrees(math.atan2(dy, dx))

        M = cv2.getRotationMatrix2D(tuple(left_eye_center), angle, 1.0)
        rotated = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))

        # Nose center
        nose_pts = np.array([(landmarks.part(i).x, landmarks.part(i).y) for i in range(27, 36)])
        nose_center = nose_pts.mean(axis=0)

        x0 = int(nose_center[0] - crop // 2)
        y0 = int(nose_center[1] - crop // 2)
        x1 = x0 + crop
        y1 = y0 + crop

        # Clip to image bounds
        x0 = max(0, x0); y0 = max(0, y0)
        x1 = min(rotated.shape[1], x1); y1 = min(rotated.shape[0], y1)
        cropped = rotated[y0:y1, x0:x1]

        out_path = os.path.join(out_dir, f"{os.path.splitext(filename)[0]}_cropped.jpg")
        cv2.imwrite(out_path, cropped)
        print(f"[OK] Saved: {out_path}")

# ----------------------------
# 5) Separation: S = SD - D (from separation.py)
# ----------------------------

def separate_specular(folder_path: str, name: str):
    """
    Create an image 'name_s.jpg' where each channel is SD - D.
    Also save RGB histograms and column-sum plots for the result.
    """
    d_path = None
    sd_path = None

    for filename in os.listdir(folder_path):
        if not filename.lower().endswith(".jpg"):
            continue
        if filename.startswith(f"{name}_d"):
            d_path = os.path.join(folder_path, filename)
        elif filename.startswith(f"{name}_sd"):
            sd_path = os.path.join(folder_path, filename)

    if not (d_path and sd_path):
        print(f"[ERROR] Could not find both '{name}_d*.jpg' and '{name}_sd*.jpg' in {folder_path}")
        return

    D = cv2.imread(d_path)
    SD = cv2.imread(sd_path)
    if D is None or SD is None:
        print("[ERROR] Cannot read input images.")
        return

    # Channel-wise subtraction
    diff = SD.astype(np.int16) - D.astype(np.int16)
    diff = np.clip(diff, 0, 255).astype(np.uint8)

    out_image = os.path.join(folder_path, f"{name}_s.jpg")
    cv2.imwrite(out_image, diff)

    # RGB histogram
    plt.figure()
    hist_r = cv2.calcHist([diff], [2], None, [256], [0, 256])
    hist_g = cv2.calcHist([diff], [1], None, [256], [0, 256])
    hist_b = cv2.calcHist([diff], [0], None, [256], [0, 256])
    plt.plot(hist_r, color='red', label='Red')
    plt.plot(hist_g, color='green', label='Green')
    plt.plot(hist_b, color='blue', label='Blue')
    plt.title('RGB Histogram (S = SD - D)')
    plt.xlabel('Pixel Value')
    plt.ylabel('Frequency')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(folder_path, f"{name}_s_histogram.jpg"))
    plt.close()

    # Column sums per channel
    r_sum = np.sum(diff[:, :, 2], axis=0)
    g_sum = np.sum(diff[:, :, 1], axis=0)
    b_sum = np.sum(diff[:, :, 0], axis=0)
    x = np.arange(len(r_sum))
    plt.figure()
    plt.plot(x, r_sum, color='red', label='Red')
    plt.plot(x, g_sum, color='green', label='Green')
    plt.plot(x, b_sum, color='blue', label='Blue')
    plt.title('Sum Across Columns (S = SD - D)')
    plt.xlabel('Image Column')
    plt.ylabel('Sum')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(folder_path, f"{name}_s_sum.jpg"))
    plt.close()

    print(f"[OK] Specular separation saved: {out_image}")

# ----------------------------
# 6) Build SD from separate R/G/B crops (specular helper)
# ----------------------------

def build_sd_from_cropped_rgb(folder_path: str, name: str):
    """
    Build a color image 'name_sd.jpg' by taking:
      - Red from 'name_red_cropped.jpg' channel R
      - Green from 'name_green_cropped.jpg' channel G
      - Blue from 'name_blue_cropped.jpg' channel B
    """
    r_path = g_path = b_path = None
    for filename in os.listdir(folder_path):
        if not filename.lower().endswith("cropped.jpg"):
            continue
        if filename.startswith(f"{name}_red"):
            r_path = os.path.join(folder_path, filename)
        elif filename.startswith(f"{name}_green"):
            g_path = os.path.join(folder_path, filename)
        elif filename.startswith(f"{name}_blue"):
            b_path = os.path.join(folder_path, filename)

    if not (r_path and g_path and b_path):
        print(f"[ERROR] Could not find {name}_red/green/blue_cropped.jpg in {folder_path}")
        return

    img_r = cv2.imread(r_path)
    img_g = cv2.imread(g_path)
    img_b = cv2.imread(b_path)
    if img_r is None or img_g is None or img_b is None:
        print("[ERROR] Cannot read one of the cropped images.")
        return

    # All must be same size
    H = min(img_r.shape[0], img_g.shape[0], img_b.shape[0])
    W = min(img_r.shape[1], img_g.shape[1], img_b.shape[1])
    img_r = img_r[:H, :W]
    img_g = img_g[:H, :W]
    img_b = img_b[:H, :W]

    new_img = np.zeros_like(img_r)
    new_img[:, :, 2] = img_r[:, :, 2]  # take R channel
    new_img[:, :, 1] = img_g[:, :, 1]  # take G channel
    new_img[:, :, 0] = img_b[:, :, 0]  # take B channel

    out_path = os.path.join(folder_path, f"{name}_sd.jpg")
    cv2.imwrite(out_path, new_img)

    # Save plots like original
    plt.figure()
    hist_r = cv2.calcHist([new_img], [2], None, [256], [0, 256])
    hist_g = cv2.calcHist([new_img], [1], None, [256], [0, 256])
    hist_b = cv2.calcHist([new_img], [0], None, [256], [0, 256])
    plt.plot(hist_r, color='red', label='Red')
    plt.plot(hist_g, color='green', label='Green')
    plt.plot(hist_b, color='blue', label='Blue')
    plt.title('RGB Histogram (Built SD)')
    plt.xlabel('Pixel Value')
    plt.ylabel('Frequency')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(folder_path, f"{name}_sd_histogram.jpg"))
    plt.close()

    r_sum = np.sum(new_img[:, :, 2], axis=0)
    g_sum = np.sum(new_img[:, :, 1], axis=0)
    b_sum = np.sum(new_img[:, :, 0], axis=0)
    x = np.arange(len(r_sum))
    plt.figure()
    plt.plot(x, r_sum, color='red', label='Red')
    plt.plot(x, g_sum, color='green', label='Green')
    plt.plot(x, b_sum, color='blue', label='Blue')
    plt.title('Sum Across Columns (Built SD)')
    plt.xlabel('Image Column')
    plt.ylabel('Sum')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(folder_path, f"{name}_sd_sum.jpg"))
    plt.close()

    print(f"[OK] Built SD image: {out_path}")

# ----------------------------
# 7) Specular binary thresholds (from specular.py)
# ----------------------------

def specular_channel_binaries(folder_path: str, thresh: int = 127):
    """
    For all files ending with 's.jpg' in a folder, threshold each channel at 'thresh'
    and save *_binary_b/g/r.jpg.
    """
    for filename in os.listdir(folder_path):
        if not filename.lower().endswith("s.jpg"):
            continue
        image_path = os.path.join(folder_path, filename)
        img = cv2.imread(image_path)
        if img is None:
            print(f"[WARN] Cannot read: {image_path}")
            continue

        b, g, r = cv2.split(img)
        _, bin_b = cv2.threshold(b, thresh, 255, cv2.THRESH_BINARY)
        _, bin_g = cv2.threshold(g, thresh, 255, cv2.THRESH_BINARY)
        _, bin_r = cv2.threshold(r, thresh, 255, cv2.THRESH_BINARY)

        cv2.imwrite(os.path.join(folder_path, filename.replace(".jpg", "_binary_b.jpg")), bin_b)
        cv2.imwrite(os.path.join(folder_path, filename.replace(".jpg", "_binary_g.jpg")), bin_g)
        cv2.imwrite(os.path.join(folder_path, filename.replace(".jpg", "_binary_r.jpg")), bin_r)

        print(f"[OK] Saved binaries for {filename}")

# ----------------------------
# CLI
# ----------------------------

def build_argparser():
    p = argparse.ArgumentParser(description="Unified Image Analysis & Decomposition Toolkit")
    sub = p.add_subparsers(dest="cmd", required=True)

    # chroma
    sp = sub.add_parser("chroma", help="Compute chroma images and S-channel plots for a folder")
    sp.add_argument("--folder", required=True, help="Folder containing .jpg images")

    # rgbstats
    sp = sub.add_parser("rgbstats", help="RGB per-channel summaries (sums/hist/row variance)")
    sp.add_argument("--folder", required=True, help="Folder containing .jpg images")
    sp.add_argument("--row", type=int, default=30, help="Row index for variance (default: 30)")

    # pipeline
    sp = sub.add_parser("pipeline", help="HSV/Chroma delta pipeline for paired *_d.jpg and *_sd.jpg")
    sp.add_argument("--folder", required=True, help="Folder containing *_d.jpg and *_sd.jpg pairs")

    # align-faces
    sp = sub.add_parser("align-faces", help="Align faces and crop around nose using dlib")
    sp.add_argument("--folder", required=True, help="Folder containing .jpg images")
    sp.add_argument("--predictor", required=True, help="Path to dlib's 68 landmarks model")
    sp.add_argument("--crop", type=int, default=1400, help="Square crop size (default: 1400)")

    # separate (S = SD - D)
    sp = sub.add_parser("separate", help="Create S = SD - D and save plots")
    sp.add_argument("--folder", required=True, help="Folder containing images")
    sp.add_argument("--name", required=True, help="Common prefix (e.g., 'display1')")

    # build-sd
    sp = sub.add_parser("build-sd", help="Build SD from _red/_green/_blue_cropped.jpg files")
    sp.add_argument("--folder", required=True, help="Folder containing cropped images")
    sp.add_argument("--name", required=True, help="Common prefix (e.g., 'display1')")

    # specular-binary
    sp = sub.add_parser("specular-binary", help="Threshold each channel for files ending with 's.jpg'")
    sp.add_argument("--folder", required=True, help="Folder containing images")
    sp.add_argument("--thresh", type=int, default=127, help="Binary threshold (default: 127)")

    return p

def main(argv=None):
    args = build_argparser().parse_args(argv)

    if args.cmd == "chroma":
        run_chroma_folder(args.folder)

    elif args.cmd == "rgbstats":
        rgb_channel_summaries(args.folder, row_index=args.row)

    elif args.cmd == "pipeline":
        run_pipeline_folder(args.folder)

    elif args.cmd == "align-faces":
        align_faces_in_folder(args.folder, args.predictor, crop=args.crop)

    elif args.cmd == "separate":
        separate_specular(args.folder, args.name)

    elif args.cmd == "build-sd":
        build_sd_from_cropped_rgb(args.folder, args.name)

    elif args.cmd == "specular-binary":
        specular_channel_binaries(args.folder, thresh=args.thresh)

if __name__ == "__main__":
    main()
