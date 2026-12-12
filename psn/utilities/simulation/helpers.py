"""Internal helpers for simulate_data.

Low-rank orthonormal basis construction and image-based true_signal coercion.
Imported by simulate_data; not part of the public simulation API.
"""

import os
import warnings

import numpy as np


def _random_orthonormal_columns(rng: np.random.RandomState, nvox: int, r: int) -> np.ndarray:
    """Return an (nvox, r) matrix with orthonormal columns."""
    if r <= 0:
        raise ValueError("r must be positive")
    A = rng.randn(nvox, r)
    Q, _ = np.linalg.qr(A, mode="reduced")
    return Q


def _align_noise_basis_lowrank(
    U_signal: np.ndarray,
    U_noise_init: np.ndarray,
    alpha: float,
    k: int,
    rng: np.random.RandomState,
) -> np.ndarray:
    """Low-rank alignment of top-k noise PCs to signal PCs.

    Produces an orthonormal (nvox, rN) matrix whose first k columns satisfy
    dot(U_noise[:,i], U_signal[:,i]) == alpha (approximately, but very close).

    This is a scalable alternative to _adjust_alignment_gradient_descent, which
    requires full (nvox, nvox) matrices.
    """
    if k <= 0:
        return U_noise_init

    if not (0.0 <= alpha <= 1.0):
        warnings.warn("align_alpha must be in [0,1]; will be clamped.")
        alpha = float(max(0.0, min(1.0, alpha)))

    nvox = U_signal.shape[0]
    rS = U_signal.shape[1]
    rN = U_noise_init.shape[1]
    k_eff = int(min(k, rS, rN, nvox // 2))
    if k_eff <= 0:
        return U_noise_init

    Usk = U_signal[:, :k_eff]

    # Construct V: k_eff orthonormal vectors orthogonal to span(Usk)
    A = rng.randn(nvox, k_eff)
    A = A - Usk @ (Usk.T @ A)
    V, _ = np.linalg.qr(A, mode="reduced")

    # Aligned block; columns remain orthonormal because Usk ⟂ V
    aligned = alpha * Usk + np.sqrt(max(0.0, 1.0 - alpha**2)) * V

    # Fill remaining noise directions from the initial noise basis, projected to the complement
    B = np.concatenate([Usk, V], axis=1)  # (nvox, 2k)
    rest = U_noise_init[:, k_eff:]
    if rest.size == 0:
        return aligned

    rest = rest - B @ (B.T @ rest)
    rest, _ = np.linalg.qr(rest, mode="reduced")

    U_noise = np.concatenate([aligned, rest], axis=1)
    return U_noise


_IMAGE_EXTS = ('jpg', 'jpeg', 'png', 'gif', 'bmp', 'tif', 'tiff', 'webp')


def _resolve_image_path(path):
    """Resolve a true_signal image string to an actual file on disk.

    If the string is already a real path, use it as-is. Otherwise treat it
    as a name and look it up in this package's bundled images/ directory, so
    e.g. true_signal='pliny' (or 'pliny.jpg') resolves to images/pliny.jpg.
    """
    import glob
    p = os.fspath(path)
    if os.path.exists(p):
        return p
    images_dir = os.path.join(os.path.dirname(__file__), 'images')
    name = os.path.basename(p)
    # 1) exact stem with a known image extension: images/<name>.<ext>
    # 2) substring match: images/*<name>*.<ext>
    for pattern in (name + '.*', '*' + name + '*'):
        for cand in sorted(glob.glob(os.path.join(images_dir, pattern))):
            if cand.rsplit('.', 1)[-1].lower() in _IMAGE_EXTS:
                return cand
    raise FileNotFoundError(
        f"true_signal {path!r} is not an existing path, and no image matching "
        f"'*{name}*' was found in {images_dir}")


def _load_image_as_array(path):
    """Load an image file into a float array normalized to [0, 1].

    Returns an (H, W) array for grayscale images or (H, W, C) for color.
    Tries Pillow first (broadest format support), then falls back to
    matplotlib's imread so the function still works in environments
    without Pillow.
    """
    path = _resolve_image_path(path)
    try:
        from PIL import Image
        with Image.open(path) as im:
            arr = np.asarray(im)
    except ImportError:
        import matplotlib.image as mpimg
        arr = mpimg.imread(path)
    arr = np.asarray(arr, dtype=float)
    # Normalize integer pixel ranges (e.g. uint8 0-255) to [0, 1]; leave
    # already-normalized float images untouched.
    if arr.size and arr.max() > 1.0:
        arr = arr / 255.0
    return arr


def _coerce_true_signal(true_signal):
    """Normalize a user-supplied true_signal into a 2D (ncond, nvox) array.

    Accepts:
      - a filepath / Path to an image file (loaded via _load_image_as_array)
      - an ndarray that is already 2D (ncond, nvox), returned as-is
      - an image-shaped ndarray (H, W) or (H, W, C); spatial dimensions are
        flattened to 2D

    This is what lets natural images stand in as the ground-truth signal so
    denoising can be eyeballed on a recognizable picture.

    For image-derived inputs the SMALLER flattened dimension is placed on the
    units axis (nvox) and the larger on conditions, purely so the O(nvox^3)
    covariance work stays cheap at runtime. Explicit 2D (ncond, nvox) arrays
    are left in the caller's orientation.
    """
    from_image = False
    if isinstance(true_signal, (str, bytes, os.PathLike)):
        true_signal = _load_image_as_array(true_signal)
        from_image = True
    arr = np.asarray(true_signal, dtype=float)
    if arr.ndim == 3:
        # (H, W, C) -> (H, W*C); flatten width × channels into one axis.
        h, w, c = arr.shape
        arr = arr.reshape(h, w * c)
        from_image = True
    elif arr.ndim != 2:
        raise ValueError(
            f"true_signal must be a filepath, a 2D (ncond, nvox) array, or an "
            f"image-shaped 2D/3D array; got an array with {arr.ndim} dims "
            f"(shape {arr.shape}).")
    # Smaller dim -> units (nvox), larger -> conditions. Image-derived only.
    if from_image and arr.shape[1] > arr.shape[0]:
        arr = arr.T
    return arr
