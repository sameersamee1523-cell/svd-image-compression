"""
svd_engine.py
-------------
Core Linear Algebra engine for Image Compression Using Singular Value
Decomposition (SVD).

Mathematical Formula
--------------------
For a grayscale matrix A of shape (m, n) with r = min(m, n):

    A = U @ Sigma @ V^T

Using economy (reduced) SVD (`full_matrices=False`):
    - U   : shape (m, r)  — left singular vectors (orthonormal columns)
    - S   : shape (r,)    — singular values sigma_1 >= sigma_2 >= ... >= sigma_r >= 0
    - V^T : shape (r, n)  — transpose of right singular vectors (orthonormal rows)

For rank K (1 <= K <= r):
    A_K = U[:, :K] @ diag(S[:K]) @ V^T[:K, :]

Mathematical SVD Storage (element count):
    - Original matrix A : m * n          (x c channels for RGB)
    - Truncated factors : K*(m + n + 1)  (x c channels for RGB)
"""

from __future__ import annotations

import io
from dataclasses import dataclass
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


SUPPORTED_FORMATS = {"PNG", "JPEG", "JPG"}


@dataclass
class ImageInfo:
    """Metadata describing the loaded input image."""
    name: str
    width: int
    height: int
    original_format: str
    original_mode: str
    file_size_bytes: int
    megapixels: float
    was_resized: bool
    original_dimensions: tuple[int, int]


@dataclass
class CompressionMetrics:
    """All numerical metrics for one rank-K SVD reconstruction."""
    k: int
    max_rank: int
    original_elements: int
    compressed_elements: int
    original_raw_bytes_u8: int
    svd_float32_bytes: int
    compression_ratio: float
    storage_saved_percent: float
    break_even_k: int
    mse: float
    rmse: float
    psnr: float
    energy_retained_percent: float
    quality_label: str


@dataclass
class CompressionLevel:
    """Represents one preset compression level (Very High / High / Medium / Low)."""
    name: str
    description: str
    k: int
    reconstructed: np.ndarray
    metrics: CompressionMetrics
    png_file_bytes: int


def format_bytes(num_bytes: int | float) -> str:
    """Format a byte count cleanly into B, KB, or MB."""
    if num_bytes < 1024:
        return f"{num_bytes:.0f} B"
    if num_bytes < 1024 ** 2:
        return f"{num_bytes / 1024:.2f} KB"
    return f"{num_bytes / (1024 ** 2):.2f} MB"


def load_image_bytes(
    image_bytes: bytes,
    filename: str,
    color: bool = True,
    max_side: int | None = None,
) -> tuple[np.ndarray, ImageInfo]:
    """
    Validate raw image bytes, open via Pillow, optionally resize for speed,
    and return a float64 NumPy matrix plus metadata.

    Raises ValueError with a user-friendly message if the file is invalid.
    """
    if not image_bytes:
        raise ValueError("The uploaded file is empty.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as raw_img:
            raw_img.load()  # Verify full decode (catches truncated/corrupt files)
            orig_format = (raw_img.format or "UNKNOWN").upper()
            raw_img = ImageOps.exif_transpose(raw_img)
            orig_mode = raw_img.mode
            orig_w, orig_h = raw_img.size

            if orig_w < 4 or orig_h < 4:
                raise ValueError(
                    f"Image is too small ({orig_w}x{orig_h}). Please upload an image at least 4x4 pixels."
                )

            # Composite transparent images (RGBA / LA / P with transparency) onto white
            if raw_img.mode in ("RGBA", "LA") or (
                raw_img.mode == "P" and "transparency" in raw_img.info
            ):
                rgba = raw_img.convert("RGBA")
                background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                img = Image.alpha_composite(background, rgba).convert("RGB")
            else:
                img = raw_img.convert("RGB")

            was_resized = False
            if max_side and max(orig_w, orig_h) > max_side:
                scale = max_side / max(orig_w, orig_h)
                new_size = (max(4, int(round(orig_w * scale))), max(4, int(round(orig_h * scale))))
                img = img.resize(new_size, Image.Resampling.LANCZOS)
                was_resized = True

            if not color:
                img = img.convert("L")

            matrix = np.array(img, dtype=np.float64)
            width, height = img.size

    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(
            "Could not read this file as a valid image. Please upload a valid JPG, JPEG, or PNG file."
        ) from exc

    info = ImageInfo(
        name=filename,
        width=width,
        height=height,
        original_format=orig_format,
        original_mode=orig_mode,
        file_size_bytes=len(image_bytes),
        megapixels=(orig_w * orig_h) / 1_000_000.0,
        was_resized=was_resized,
        original_dimensions=(orig_w, orig_h),
    )
    return matrix, info


def compute_svd(matrix: np.ndarray):
    """
    Compute economy (reduced) SVD using NumPy.

    Returns:
      - Grayscale (m, n)  -> (U, S, Vt)
      - Color (m, n, 3)   -> [(U_R, S_R, Vt_R), (U_G, S_G, Vt_G), (U_B, S_B, Vt_B)]
    """
    if matrix.ndim == 2:
        return np.linalg.svd(matrix, full_matrices=False)
    if matrix.ndim == 3 and matrix.shape[2] == 3:
        return [
            np.linalg.svd(matrix[:, :, c], full_matrices=False)
            for c in range(3)
        ]
    raise ValueError(f"Unsupported matrix shape: {matrix.shape}")


def reconstruct_channel(U: np.ndarray, S: np.ndarray, Vt: np.ndarray, k: int) -> np.ndarray:
    """
    Compute A_k = U[:, :k] @ diag(S[:k]) @ Vt[:k, :].
    Broadcasting `(U[:, :k] * S[:k]) @ Vt[:k, :]` is mathematically identical
    to multiplying by diag(S[:k]) and avoids allocating an extra k x k matrix.
    """
    return (U[:, :k] * S[:k]) @ Vt[:k, :]


def reconstruct_matrix(svd_data, k: int, is_color: bool) -> np.ndarray:
    """Reconstruct a grayscale or RGB image matrix using the top K singular values."""
    if not is_color:
        U, S, Vt = svd_data
        rec = reconstruct_channel(U, S, Vt, k)
    else:
        channels = [reconstruct_channel(U, S, Vt, k) for (U, S, Vt) in svd_data]
        rec = np.stack(channels, axis=2)
    return np.clip(rec, 0.0, 255.0)


def rank_one_layer(svd_data, index: int, is_color: bool) -> np.ndarray:
    """
    Compute the single rank-1 outer product matrix: sigma_i * (u_i @ v_i^T).
    Useful for teaching how SVD builds an image layer by layer.
    """
    if not is_color:
        U, S, Vt = svd_data
        layer = S[index] * np.outer(U[:, index], Vt[index, :])
    else:
        layers = [
            S[index] * np.outer(U[:, index], Vt[index, :])
            for (U, S, Vt) in svd_data
        ]
        layer = np.stack(layers, axis=2)
    return layer


def break_even_rank(shape: tuple[int, ...]) -> int:
    """
    Largest integer K where mathematical SVD factor storage is <= original matrix elements:
        K * (m + n + 1) <= m * n   =>   K <= floor(m * n / (m + n + 1))
    """
    m, n = shape[0], shape[1]
    return int((m * n) // (m + n + 1))


def energy_retained(svd_data, k: int, is_color: bool) -> float:
    """
    Percentage of total squared Frobenius norm (energy) preserved by the top K singular values:
        sum(sigma_1^2 ... sigma_k^2) / sum(sigma_1^2 ... sigma_r^2) * 100
    """
    if not is_color:
        _, S, _ = svd_data
        s_sq = S ** 2
        total = float(np.sum(s_sq))
        return 100.0 if total == 0 else float(np.sum(s_sq[:k]) / total * 100.0)

    kept = sum(float(np.sum((S[:k]) ** 2)) for (_, S, _) in svd_data)
    total = sum(float(np.sum(S ** 2)) for (_, S, _) in svd_data)
    return 100.0 if total == 0 else float(kept / total * 100.0)


def quality_label_from_psnr(psnr: float) -> str:
    """Return a qualitative image quality rating from PSNR (dB)."""
    if np.isinf(psnr):
        return "Exact"
    if psnr >= 40.0:
        return "Excellent"
    if psnr >= 30.0:
        return "Good"
    if psnr >= 25.0:
        return "Fair"
    if psnr >= 20.0:
        return "Low"
    return "Very Low"


def compute_metrics(
    original: np.ndarray,
    reconstructed: np.ndarray,
    svd_data,
    k: int,
) -> CompressionMetrics:
    """Calculate all storage and image-quality metrics for a given rank K."""
    is_color = original.ndim == 3
    m, n = original.shape[0], original.shape[1]
    channels = original.shape[2] if is_color else 1
    max_rank = min(m, n)

    original_elements = m * n * channels
    compressed_elements = k * (m + n + 1) * channels

    # Raw byte equivalents (clearly separated from encoded PNG/JPEG file sizes)
    original_raw_bytes_u8 = original_elements  # 1 byte per uint8 pixel/channel
    svd_float32_bytes = compressed_elements * 4  # 4 bytes per float32 factor entry

    ratio = original_elements / compressed_elements
    saved_pct = (1.0 - compressed_elements / original_elements) * 100.0

    mse = float(np.mean((original - reconstructed) ** 2))
    rmse = float(np.sqrt(mse))
    psnr = float("inf") if mse == 0.0 else float(20.0 * np.log10(255.0 / rmse))
    energy = energy_retained(svd_data, k, is_color)

    return CompressionMetrics(
        k=k,
        max_rank=max_rank,
        original_elements=original_elements,
        compressed_elements=compressed_elements,
        original_raw_bytes_u8=original_raw_bytes_u8,
        svd_float32_bytes=svd_float32_bytes,
        compression_ratio=ratio,
        storage_saved_percent=saved_pct,
        break_even_k=break_even_rank(original.shape),
        mse=mse,
        rmse=rmse,
        psnr=psnr,
        energy_retained_percent=energy,
        quality_label=quality_label_from_psnr(psnr),
    )


def encode_image_bytes(
    matrix: np.ndarray,
    fmt: str = "PNG",
    jpeg_quality: int = 92,
) -> bytes:
    """Encode a matrix (float or uint8) to PNG or JPEG bytes in memory."""
    clipped = np.clip(matrix, 0, 255).astype(np.uint8)
    img = Image.fromarray(clipped)
    buffer = io.BytesIO()

    upper_fmt = fmt.upper()
    if upper_fmt in ("JPG", "JPEG"):
        if img.mode != "RGB":
            img = img.convert("RGB")
        img.save(buffer, format="JPEG", quality=jpeg_quality, optimize=True)
    else:
        img.save(buffer, format="PNG", optimize=True)

    return buffer.getvalue()


def get_four_compression_levels(
    original: np.ndarray,
    svd_data,
) -> list[CompressionLevel]:
    """
    Build four distinct, ordered compression levels adapted to the image's rank:
    Very High, High, Medium, and Low compression.
    """
    is_color = original.ndim == 3
    max_rank = min(original.shape[0], original.shape[1])

    # Target fractions of rank (kept well below break-even when possible)
    fractions = [0.02, 0.06, 0.14, 0.30]
    raw_ks = [max(1, min(max_rank, int(round(max_rank * f)))) for f in fractions]

    # Ensure strictly increasing K values even for very small images
    ordered_ks: list[int] = []
    for candidate in raw_ks:
        if not ordered_ks:
            ordered_ks.append(candidate)
        else:
            nxt = max(candidate, ordered_ks[-1] + 1)
            ordered_ks.append(min(max_rank, nxt))

    # If capped at max_rank caused duplicates, backfill cleanly
    if len(set(ordered_ks)) < 4 and max_rank >= 4:
        ordered_ks = [1, max(2, max_rank // 4), max(3, max_rank // 2), max_rank]

    specs = [
        ("Very High Compression", "Aggressive rank reduction; keeps only dominant global structure."),
        ("High Compression", "Strong compression; shapes are clear with noticeable edge softness."),
        ("Medium Compression", "Balanced trade-off between storage savings and visual sharpness."),
        ("Low Compression", "High fidelity reconstruction retaining fine textures and crisp edges."),
    ]

    levels: list[CompressionLevel] = []
    for (name, desc), k in zip(specs, ordered_ks):
        rec = reconstruct_matrix(svd_data, k, is_color)
        metrics = compute_metrics(original, rec, svd_data, k)
        png_bytes = encode_image_bytes(rec, fmt="PNG")
        levels.append(
            CompressionLevel(
                name=name,
                description=desc,
                k=k,
                reconstructed=rec,
                metrics=metrics,
                png_file_bytes=len(png_bytes),
            )
        )
    return levels


def evaluate_k_sweep(
    original: np.ndarray,
    svd_data,
    num_points: int = 24,
) -> dict[str, list[float]]:
    """
    Evaluate real SVD metrics across a smooth sequence of K values for
    plotting K vs Quality and K vs Storage graphs.
    """
    is_color = original.ndim == 3
    max_rank = min(original.shape[0], original.shape[1])

    # Denser sampling near small K where curves change fastest
    lin_part = np.linspace(1, max_rank, num_points)
    low_part = np.array([1, 2, 3, 5, 10, 15, 20, 30, 50, 75, 100])
    combined = sorted(
        {int(round(v)) for v in np.concatenate([lin_part, low_part]) if 1 <= int(round(v)) <= max_rank}
    )

    k_list: list[int] = []
    psnr_list: list[float] = []
    mse_list: list[float] = []
    rmse_list: list[float] = []
    energy_list: list[float] = []
    stored_list: list[int] = []
    ratio_list: list[float] = []
    saved_list: list[float] = []

    for k in combined:
        rec = reconstruct_matrix(svd_data, k, is_color)
        met = compute_metrics(original, rec, svd_data, k)
        k_list.append(k)
        # Cap inf PSNR for chart rendering if k == max_rank
        psnr_list.append(65.0 if np.isinf(met.psnr) else met.psnr)
        mse_list.append(met.mse)
        rmse_list.append(met.rmse)
        energy_list.append(met.energy_retained_percent)
        stored_list.append(met.compressed_elements)
        ratio_list.append(met.compression_ratio)
        saved_list.append(met.storage_saved_percent)

    return {
        "k": k_list,
        "psnr": psnr_list,
        "mse": mse_list,
        "rmse": rmse_list,
        "energy": energy_list,
        "stored": stored_list,
        "ratio": ratio_list,
        "saved": saved_list,
    }


def extract_submatrix_preview(matrix: np.ndarray, rows: int = 5, cols: int = 5) -> np.ndarray:
    """Return a small rounded top-left corner slice of a 2D matrix for display."""
    r = min(rows, matrix.shape[0])
    c = min(cols, matrix.shape[1])
    return np.round(matrix[:r, :c], 3)
