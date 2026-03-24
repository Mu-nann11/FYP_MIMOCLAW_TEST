"""
alignment.py
Core image registration functions for multi-channel, multi-cycle tissue images.

Three methods are provided:
  - phaseCorrelate : shift-only, fast, frequency-domain
  - ECC            : translation+rotation, iterative, robust to illumination
  - ORB+RANSAC     : feature-keypoint based, suitable for textured images

All align_* functions accept grayscale or color images (any dtype) and return
uint16 aligned images.  They also return the 2×3 affine transform matrix M and
the shift tuple (dx, dy) for reporting / chaining.
"""

import cv2
import numpy as np
import tifffile
from pathlib import Path


# ── Internal helpers ──────────────────────────────────────────────────────────

def _to_gray(img: np.ndarray) -> np.ndarray:
    """Convert image to float32 grayscale. Preserves shape."""
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return img.astype(np.float32)


def _norm_to_uint16(img: np.ndarray) -> np.ndarray:
    """Normalise float32 image to uint16 [0, 65535] preserving relative intensities."""
    if img.dtype == np.uint16:
        return img
    img_f = img.astype(np.float32)
    mn, mx = img_f.min(), img_f.max()
    if mx <= mn:
        return np.zeros_like(img_f, dtype=np.uint16)
    return (((img_f - mn) / (mx - mn)) * 65535.0).clip(0, 65535).astype(np.uint16)


def _build_affine(dx: float, dy: float, angle: float = 0.0,
                  scale: float = 1.0) -> np.ndarray:
    """Build a 2×3 affine matrix from shift, rotation (rad) and scale."""
    ca, sa = np.cos(angle) * scale, np.sin(angle) * scale
    return np.float32([[ca, -sa, dx], [sa, ca, dy]])


def _apply_affine(src: np.ndarray, M: np.ndarray,
                  ref_shape: tuple) -> np.ndarray:
    """Apply affine transform M to src, output shape = ref_shape. Returns uint16."""
    h, w = ref_shape[:2]
    if src.ndim == 3:
        out = np.zeros((h, w, src.shape[2]), dtype=src.dtype)
        for c in range(src.shape[2]):
            out[:, :, c] = cv2.warpAffine(
                src[:, :, c], M, (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    else:
        out = cv2.warpAffine(
            src, M, (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return _norm_to_uint16(out.astype(np.float32))


# ── Public API ────────────────────────────────────────────────────────────────

def align_by_shift(dapi, target):
    """
    Shift-based alignment using phase correlation.

    Returns: (aligned_uint16, M_2x3, (dx, dy))
    """
    dapi_gray = _to_gray(dapi)
    tgt_gray  = _to_gray(target)

    (dx, dy), _ = cv2.phaseCorrelate(dapi_gray, tgt_gray)

    max_shift = min(dapi_gray.shape[:2]) * 0.10
    if abs(dx) > max_shift or abs(dy) > max_shift:
        print(f"  [phaseCorrelate] WARNING: shift ({dx:.1f}, {dy:.1f}) > 10% of "
              f"image size, using identity.")
        dx, dy = 0.0, 0.0

    M = np.float32([[1, 0, dx], [0, 1, dy]])
    aligned = _apply_affine(tgt_gray, M, dapi_gray.shape)
    return aligned, M, (float(dx), float(dy))


def align_by_ecc(dapi, target, scale_factor=1.0, max_iter=100, eps=1e-6):
    """
    ECC-based alignment: translation + rotation (MOTION_EUCLIDEAN).

    Args:
        dapi        : reference image (any dtype/channels)
        target      : target image to align
        scale_factor: downsample factor to accelerate; 0 = auto
        max_iter    : max ECC iterations
        eps         : convergence threshold

    Returns: (aligned_uint16, M_2x3, (dx, dy))
    """
    dapi_gray = _to_gray(dapi)
    tgt_gray  = _to_gray(target)

    if scale_factor == 0:
        scale_factor = max(0.1, 1000.0 / max(dapi_gray.shape))

    ref = cv2.resize(dapi_gray, None, fx=scale_factor, fy=scale_factor)
    tgt = cv2.resize(tgt_gray,  None, fx=scale_factor, fy=scale_factor)
    ref_n = cv2.normalize(ref, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    tgt_n = cv2.normalize(tgt, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    M_init = np.eye(2, 3, dtype=np.float32)
    try:
        _, M = cv2.findTransformECC(
            ref_n, tgt_n, M_init,
            cv2.MOTION_EUCLIDEAN,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, max_iter, eps),
        )
    except cv2.error as exc:
        print(f"  [ECC] failed ({exc}), falling back to phaseCorrelate")
        return align_by_shift(dapi, target)

    angle  = cv2.norm(M[0, :2], cv2.NORM_L2)
    cos_a, sin_a = M[0, 0] / (angle + 1e-8), M[0, 1] / (angle + 1e-8)
    full_M = np.float32([
        [cos_a, -sin_a, M[0, 2] / scale_factor],
        [sin_a,  cos_a, M[1, 2] / scale_factor],
    ])

    aligned = _apply_affine(tgt_gray, full_M, dapi_gray.shape)
    dx, dy = M[0, 2] / scale_factor, M[1, 2] / scale_factor
    return aligned, full_M, (float(dx), float(dy))


def align_by_orb(dapi, target, n_features=2000, ratio_thresh=0.75,
                 ransac_thresh=5.0):
    """
    ORB keypoint matching + RANSAC affine estimation.

    Returns: (aligned_uint16, M_2x3, (dx, dy))
    """
    dapi_gray = _to_gray(dapi)
    tgt_gray  = _to_gray(target)

    ref_n = cv2.normalize(dapi_gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    tgt_n = cv2.normalize(tgt_gray,  None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    orb = cv2.ORB_create(nfeatures=n_features)
    kp1, desc1 = orb.detectAndCompute(ref_n, None)
    kp2, desc2 = orb.detectAndCompute(tgt_n, None)

    if desc1 is None or desc2 is None or len(kp1) < 4 or len(kp2) < 4:
        print("  [ORB] insufficient keypoints, falling back to phaseCorrelate")
        return align_by_shift(dapi, target)

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(desc1, desc2, k=2)
    good = [m for m, n in matches if m.distance < ratio_thresh * n.distance]

    if len(good) < 4:
        print("  [ORB] insufficient good matches, falling back to phaseCorrelate")
        return align_by_shift(dapi, target)

    src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    M, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                           ransacReprojThreshold=ransac_thresh)
    if M is None:
        print("  [ORB] RANSAC failed, falling back to phaseCorrelate")
        return align_by_shift(dapi, target)

    dx, dy = M[0, 2], M[1, 2]
    max_s = min(dapi_gray.shape[:2]) * 0.10
    if abs(dx) > max_s * 5 or abs(dy) > max_s * 5:
        print(f"  [ORB] WARNING: shift ({dx:.1f}, {dy:.1f}) too large, "
              f"falling back to phaseCorrelate")
        return align_by_shift(dapi, target)

    aligned = _apply_affine(tgt_gray, M, dapi_gray.shape)
    return aligned, M, (float(dx), float(dy))


def align(dapi, target, method="ecc", **kwargs):
    """
    Unified dispatch to one of the three alignment methods.

    Args:
        dapi   : reference image
        target : target image to align to dapi
        method : "phasecorrelate" | "ecc" | "orb"
        **kwargs : forwarded to the specific method

    Returns: (aligned_uint16, M_2x3, (dx, dy))
    """
    method = method.lower()
    if method == "ecc":
        return align_by_ecc(dapi, target, **kwargs)
    if method == "orb":
        return align_by_orb(dapi, target, **kwargs)
    return align_by_shift(dapi, target)


# ── TIFF export ──────────────────────────────────────────────────────────────

def apply_transform(raw_img: np.ndarray, M: np.ndarray,
                    ref_shape: tuple) -> np.ndarray:
    """
    Apply a pre-computed 2×3 affine transform M to a raw (unprocessed) image.
    The raw pixel values are preserved; only geometric alignment is applied.

    Args:
        raw_img   : original image as loaded (uint16, uint8, float …)
        M         : 2×3 affine matrix returned by any align_* function
        ref_shape : (H, W) of the reference image — output will have this shape

    Returns: uint16 aligned image.
    """
    ref_h, ref_w = ref_shape[:2]
    if raw_img.ndim == 3:
        out_chans = []
        for c in range(raw_img.shape[2]):
            wc = cv2.warpAffine(
                raw_img[:, :, c].astype(np.float32), M, (ref_w, ref_h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )
            out_chans.append(wc)
        out = np.stack(out_chans, axis=-1)
    else:
        out = cv2.warpAffine(
            raw_img.astype(np.float32), M, (ref_w, ref_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
    return _norm_to_uint16(out)


def save_aligned(img: np.ndarray, path: str | Path,
                 photometric: str = "minisblack") -> None:
    """
    Save a uint16 (or uint8) aligned image as a tiled/compressed TIFF.

    Args:
        img        : image array (uint16 preferred; float32/float64 auto-normalised)
        path       : output file path
        photometric: "minisblack" (grayscale) or "miniswhite"
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if img.dtype not in (np.uint16, np.uint8):
        img = _norm_to_uint16(img)

    tifffile.imwrite(
        str(path),
        img,
        photometric=photometric,
        compression="lzw",
        tile=(256, 256),
    )
