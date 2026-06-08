# -*- coding: utf-8 -*-
"""
Generate all 15 degradation classes from a folder of clear images.

Base degradations (4): low (low-light), haze, blur, noise.
Composite classes (15 total) are every combination of those four, applied in a
fixed physical order:  low -> haze -> blur -> noise
(illumination in-scene, then atmospheric haze, then optical/motion blur, then
sensor noise added last).

Every degraded version of a given file is derived from the SAME clear image and
keeps the SAME filename, so makedataset.py can stack clear/<name> with every
<class>/<name> by matching filenames.

Unlike syn_data/syn_data.py (which needs per-image depth + light maps), this is
fully self-contained: it only needs the clear images.

Usage:
    python make_degradations.py --clear-dir ./image/CDD-11_train/clear \
                                --out-root  ./image/CDD-11_train
"""

import os
import argparse
import numpy as np
import cv2

# Canonical base-degradation order (must match the class-name ordering used
# across the project: low < haze < blur < noise).
BASE_ORDER = ['low', 'haze', 'blur', 'noise']

# The 15 degradation classes (every non-empty combination of the 4 bases).
DEGRADATION_CLASSES = [
    'low', 'haze', 'blur', 'noise',
    'low_haze', 'low_blur', 'low_noise', 'haze_blur', 'haze_noise', 'blur_noise',
    'low_haze_blur', 'low_haze_noise', 'low_blur_noise', 'haze_blur_noise',
    'low_haze_blur_noise',
]


# ---------------------------------------------------------------------------
# Base degradation functions. Each takes/returns a float image in [0, 1] (BGR).
# `rng` is a per-image numpy Generator so a given file is reproducible and all
# of its degraded versions share consistent parameters.
# ---------------------------------------------------------------------------

def motion_blur_kernel(length, angle_deg):
    """A normalized linear motion-blur kernel of given length and angle."""
    length = max(3, int(length) | 1)  # force odd, >= 3
    kernel = np.zeros((length, length), dtype=np.float32)
    kernel[length // 2, :] = 1.0      # horizontal line
    M = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, M, (length, length))
    s = kernel.sum()
    return kernel / s if s > 0 else kernel


def syn_blur(img, rng):
    length = rng.integers(9, 23)              # blur strength (pixels)
    angle = rng.uniform(0, 180)               # motion direction
    k = motion_blur_kernel(length, angle)
    return np.clip(cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT), 0, 1)


def syn_noise(img, rng):
    sigma = rng.uniform(0.03, 0.09)           # Gaussian sensor noise
    return np.clip(img + rng.normal(0, sigma, img.shape), 0, 1)


def syn_low(img, rng):
    gamma = rng.uniform(1.8, 3.0)             # >1 darkens
    scale = rng.uniform(0.30, 0.60)           # overall dimming
    out = (img ** gamma) * scale
    out = out + rng.normal(0, rng.uniform(0.01, 0.03), img.shape)  # faint read noise
    return np.clip(out, 0, 1)


def syn_haze(img, rng):
    # Atmospheric scattering with a synthetic, smoothly-varying transmission map
    # (no depth map needed). Lower t -> heavier haze.
    h, w = img.shape[:2]
    depth = rng.random((h // 16 + 1, w // 16 + 1)).astype(np.float32)
    depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_CUBIC)
    depth = cv2.GaussianBlur(depth, (0, 0), sigmaX=max(h, w) / 40.0)
    depth = (depth - depth.min()) / (np.ptp(depth) + 1e-6)
    beta = rng.uniform(1.2, 2.4)
    t = np.exp(-beta * depth)[:, :, None]     # transmission, shape (h, w, 1)
    A = rng.uniform(0.7, 0.95)                # atmospheric light (slightly tinted)
    A = np.clip(A + rng.uniform(-0.03, 0.03, 3), 0, 1)
    return np.clip(img * t + A * (1 - t), 0, 1)


SYN_FN = {'low': syn_low, 'haze': syn_haze, 'blur': syn_blur, 'noise': syn_noise}


def apply_class(clear_img, class_name, rng):
    """Apply the base degradations named in `class_name`, in canonical order."""
    tokens = class_name.split('_')
    out = clear_img
    for base in BASE_ORDER:           # enforce low -> haze -> blur -> noise
        if base in tokens:
            out = SYN_FN[base](out, rng)
    return out


def main(args):
    clear_files = sorted(
        f for f in os.listdir(args.clear_dir)
        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
    )
    if not clear_files:
        print(f'No images found in {args.clear_dir}')
        return

    # Create one output folder per class.
    for c in DEGRADATION_CLASSES:
        os.makedirs(os.path.join(args.out_root, c), exist_ok=True)

    print(f'Generating {len(DEGRADATION_CLASSES)} classes for {len(clear_files)} images...')
    for idx, fname in enumerate(clear_files):
        clear = cv2.imread(os.path.join(args.clear_dir, fname))
        if clear is None:
            print(f'  ! skip unreadable: {fname}')
            continue
        clear = clear.astype(np.float32) / 255.0

        for c in DEGRADATION_CLASSES:
            # Per-(image, class) seed -> reproducible and independent across classes.
            rng = np.random.default_rng(args.seed + idx * 100 + DEGRADATION_CLASSES.index(c))
            degraded = apply_class(clear, c, rng)
            out_path = os.path.join(args.out_root, c, fname)
            cv2.imwrite(out_path, (degraded * 255.0).round().astype(np.uint8))

        if (idx + 1) % 50 == 0 or idx + 1 == len(clear_files):
            print(f'  ...{idx + 1}/{len(clear_files)} images done')

    print('Done. All 15 degradation folders are populated alongside clear/.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Synthesize 15 degradation classes from clear images')
    parser.add_argument('--clear-dir', type=str, default='./image/CDD-11_train/clear',
                        help='Folder of clean/clear ground-truth images')
    parser.add_argument('--out-root', type=str, default='./image/CDD-11_train',
                        help='Root folder under which the 15 class subfolders are written')
    parser.add_argument('--seed', type=int, default=0, help='Base RNG seed for reproducibility')
    args = parser.parse_args()
    main(args)
