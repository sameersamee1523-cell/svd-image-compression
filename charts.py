"""
charts.py
---------
Theme-aware (Light & Dark) Matplotlib visualizations for the SVD Image
Compression dashboard.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


def _palette(dark: bool) -> dict[str, str]:
    if dark:
        return {
            "bg": "#0F172A",
            "panel": "#1E293B",
            "text": "#F1F5F9",
            "muted": "#94A3B8",
            "grid": "#334155",
            "primary": "#60A5FA",
            "secondary": "#2DD4BF",
            "accent": "#FBBF24",
            "danger": "#F87171",
            "purple": "#A78BFA",
        }
    return {
        "bg": "#FFFFFF",
        "panel": "#F8FAFC",
        "text": "#0F172A",
        "muted": "#475569",
        "grid": "#E2E8F0",
        "primary": "#2563EB",
        "secondary": "#0D9488",
        "accent": "#D97706",
        "danger": "#DC2626",
        "purple": "#7C3AED",
    }


def _style_axis(ax, pal: dict[str, str]) -> None:
    ax.set_facecolor(pal["panel"])
    ax.tick_params(colors=pal["muted"], labelsize=9)
    ax.xaxis.label.set_color(pal["text"])
    ax.yaxis.label.set_color(pal["text"])
    ax.title.set_color(pal["text"])
    for spine in ax.spines.values():
        spine.set_color(pal["grid"])
    ax.grid(True, color=pal["grid"], linewidth=0.7, alpha=0.8)


def plot_side_by_side_comparison(
    original: np.ndarray,
    reconstructed: np.ndarray,
    k: int,
    ratio: float,
    saved_pct: float,
    psnr: float,
    energy_pct: float,
    is_color: bool,
    show_diff: bool = True,
    dark: bool = False,
) -> plt.Figure:
    """Plot Original vs Compressed (plus optional Absolute Error Heatmap)."""
    pal = _palette(dark)
    cols = 3 if show_diff else 2
    fig, axes = plt.subplots(1, cols, figsize=(5.2 * cols, 4.6), facecolor=pal["bg"])
    axes = np.atleast_1d(axes).flatten()

    cmap = None if is_color else "gray"
    orig_u8 = np.clip(original, 0, 255).astype(np.uint8)
    rec_u8 = np.clip(reconstructed, 0, 255).astype(np.uint8)
    m, n = original.shape[0], original.shape[1]

    axes[0].imshow(orig_u8, cmap=cmap, vmin=0, vmax=255)
    axes[0].set_title(f"Original Image\n{m} × {n} px | 1.00:1", color=pal["text"], fontsize=11, fontweight="bold", pad=10)
    axes[0].axis("off")

    psnr_text = "∞ dB" if np.isinf(psnr) else f"{psnr:.2f} dB"
    axes[1].imshow(rec_u8, cmap=cmap, vmin=0, vmax=255)
    axes[1].set_title(
        f"Compressed (K = {k})\nRatio: {ratio:.2f}:1 ({saved_pct:+.1f}%) | PSNR: {psnr_text} | Energy: {energy_pct:.2f}%",
        color=pal["text"],
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    axes[1].axis("off")

    if show_diff:
        diff = np.abs(original - reconstructed)
        if diff.ndim == 3:
            diff = np.mean(diff, axis=2)
        im = axes[2].imshow(diff, cmap="magma", vmin=0, vmax=max(25.0, float(np.percentile(diff, 99.5))))
        axes[2].set_title(
            f"Absolute Error Map |A − Aₖ|\nMean error: {np.mean(diff):.2f} px",
            color=pal["text"],
            fontsize=10.5,
            fontweight="bold",
            pad=10,
        )
        axes[2].axis("off")
        cbar = fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
        cbar.ax.tick_params(colors=pal["muted"], labelsize=8)
        cbar.outline.set_edgecolor(pal["grid"])

    fig.tight_layout(w_pad=1.8, rect=[0, 0, 1, 0.96])
    return fig


def plot_singular_value_distribution(
    svd_data,
    selected_k: int,
    is_color: bool,
    dark: bool = False,
) -> plt.Figure:
    """Plot log-scale singular values and cumulative explained energy %."""
    pal = _palette(dark)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), facecolor=pal["bg"])

    if not is_color:
        _, S, _ = svd_data
        mask = S > 0
        idx = np.arange(1, len(S) + 1)[mask]
        ax1.semilogy(idx, S[mask], color=pal["primary"], linewidth=2.1, label="Singular values (σᵢ)")
        s_sq = S ** 2
        total = np.sum(s_sq)
        cum_energy = np.cumsum(s_sq) / total * 100.0 if total > 0 else np.zeros_like(s_sq)
    else:
        channels = [("Red", "#EF4444"), ("Green", "#22C55E"), ("Blue", "#3B82F6")]
        for (name, color), (_, S, _) in zip(channels, svd_data):
            mask = S > 0
            idx = np.arange(1, len(S) + 1)[mask]
            ax1.semilogy(idx, S[mask], color=color, linewidth=1.7, alpha=0.9, label=f"{name} channel")
        s_sq_sum = sum(S ** 2 for (_, S, _) in svd_data)
        total = np.sum(s_sq_sum)
        cum_energy = np.cumsum(s_sq_sum) / total * 100.0 if total > 0 else np.zeros_like(s_sq_sum)

    ax1.axvline(selected_k, color=pal["accent"], linestyle="--", linewidth=1.8, label=f"Selected K = {selected_k}")
    ax1.set_title("Singular Value Spectrum (Log Scale)", fontweight="bold", fontsize=11.5)
    ax1.set_xlabel("Singular Value Index (i)")
    ax1.set_ylabel(r"Magnitude ($\sigma_i$)")
    _style_axis(ax1, pal)
    ax1.legend(facecolor=pal["bg"], edgecolor=pal["grid"], labelcolor=pal["text"], fontsize=8.5)

    r_indices = np.arange(1, len(cum_energy) + 1)
    k_energy = cum_energy[min(selected_k, len(cum_energy)) - 1]
    ax2.plot(r_indices, cum_energy, color=pal["secondary"], linewidth=2.2, label="Cumulative energy %")
    ax2.fill_between(r_indices[:selected_k], cum_energy[:selected_k], color=pal["secondary"], alpha=0.18)
    ax2.axvline(selected_k, color=pal["accent"], linestyle="--", linewidth=1.8)
    ax2.scatter([selected_k], [k_energy], color=pal["accent"], s=55, zorder=5, label=f"K={selected_k}: {k_energy:.2f}%")
    ax2.set_title("Cumulative Explained Energy", fontweight="bold", fontsize=11.5)
    ax2.set_xlabel("Rank K")
    ax2.set_ylabel("Energy Retained (%)")
    ax2.set_ylim(0, 105)
    _style_axis(ax2, pal)
    ax2.legend(facecolor=pal["bg"], edgecolor=pal["grid"], labelcolor=pal["text"], fontsize=8.5, loc="lower right")

    fig.tight_layout(w_pad=2.4)
    return fig


def plot_quality_vs_k(
    sweep: dict[str, list[float]],
    selected_k: int,
    selected_psnr: float,
    selected_mse: float,
    dark: bool = False,
) -> plt.Figure:
    """Plot K vs PSNR (dB) and K vs MSE from real SVD reconstructions."""
    pal = _palette(dark)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), facecolor=pal["bg"])

    ks = sweep["k"]
    ax1.plot(ks, sweep["psnr"], color=pal["secondary"], linewidth=2.2, marker="o", markersize=4, label="PSNR (dB)")
    ax1.axhline(30.0, color=pal["muted"], linestyle=":", linewidth=1.2, label="30 dB (Good threshold)")
    ax1.axvline(selected_k, color=pal["accent"], linestyle="--", linewidth=1.6)
    plot_psnr = 65.0 if np.isinf(selected_psnr) else selected_psnr
    ax1.scatter([selected_k], [plot_psnr], color=pal["accent"], s=70, zorder=5, label=f"K={selected_k}: {plot_psnr:.1f} dB")
    ax1.set_title("K vs Reconstruction Quality (PSNR)", fontweight="bold", fontsize=11.5)
    ax1.set_xlabel("Number of Singular Values (K)")
    ax1.set_ylabel("PSNR (dB) — higher is better")
    _style_axis(ax1, pal)
    ax1.legend(facecolor=pal["bg"], edgecolor=pal["grid"], labelcolor=pal["text"], fontsize=8.5, loc="lower right")

    ax2.plot(ks, sweep["mse"], color=pal["danger"], linewidth=2.2, marker="s", markersize=4, label="MSE")
    ax2.axvline(selected_k, color=pal["accent"], linestyle="--", linewidth=1.6)
    ax2.scatter([selected_k], [selected_mse], color=pal["accent"], s=70, zorder=5, label=f"K={selected_k}: {selected_mse:.2f}")
    ax2.set_title("K vs Mean Squared Error (MSE)", fontweight="bold", fontsize=11.5)
    ax2.set_xlabel("Number of Singular Values (K)")
    ax2.set_ylabel("MSE — lower is better")
    _style_axis(ax2, pal)
    ax2.legend(facecolor=pal["bg"], edgecolor=pal["grid"], labelcolor=pal["text"], fontsize=8.5, loc="upper right")

    fig.tight_layout(w_pad=2.4)
    return fig


def plot_storage_vs_k(
    sweep: dict[str, list[float]],
    original_elements: int,
    break_even: int,
    selected_k: int,
    selected_stored: int,
    dark: bool = False,
) -> plt.Figure:
    """Plot K vs SVD factor storage count with original baseline and break-even line."""
    pal = _palette(dark)
    fig, ax = plt.subplots(figsize=(10.5, 4.2), facecolor=pal["bg"])

    ks = np.array(sweep["k"])
    stored = np.array(sweep["stored"]) / 1000.0
    orig_k = original_elements / 1000.0

    ax.plot(ks, stored, color=pal["purple"], linewidth=2.4, label="SVD Factor Storage  K(m + n + 1)")
    ax.axhline(orig_k, color=pal["danger"], linestyle="--", linewidth=1.8, label=f"Original Matrix Storage ({original_elements:,} values)")
    ax.axvline(break_even, color=pal["secondary"], linestyle=":", linewidth=2.0, label=f"Break-even K = {break_even}")

    # Shade compression zone vs expansion zone
    comp_mask = ks <= break_even
    if np.any(comp_mask):
        ax.fill_between(ks[comp_mask], stored[comp_mask], orig_k, color=pal["secondary"], alpha=0.14, label="Savings zone")
    exp_mask = ks >= break_even
    if np.any(exp_mask):
        ax.fill_between(ks[exp_mask], orig_k, stored[exp_mask], color=pal["danger"], alpha=0.12, label="Expansion zone (larger than original)")

    ax.scatter([selected_k], [selected_stored / 1000.0], color=pal["accent"], s=80, zorder=6, label=f"Selected K = {selected_k}")
    ax.set_title("K vs Mathematical SVD Storage Requirement", fontweight="bold", fontsize=12)
    ax.set_xlabel("Number of Singular Values (K)")
    ax.set_ylabel("Stored Numeric Values (thousands)")
    _style_axis(ax, pal)
    ax.legend(facecolor=pal["bg"], edgecolor=pal["grid"], labelcolor=pal["text"], fontsize=8.5, loc="upper left")

    fig.tight_layout()
    return fig


def plot_four_levels_grid(
    original: np.ndarray,
    levels: list,
    is_color: bool,
    dark: bool = False,
) -> plt.Figure:
    """Display the 4 preset compression levels side-by-side in a 2×2 grid."""
    pal = _palette(dark)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.6), facecolor=pal["bg"])
    axes = axes.flatten()
    cmap = None if is_color else "gray"

    for ax, lvl in zip(axes, levels):
        img_u8 = np.clip(lvl.reconstructed, 0, 255).astype(np.uint8)
        psnr_str = "∞" if np.isinf(lvl.metrics.psnr) else f"{lvl.metrics.psnr:.2f} dB"
        ax.imshow(img_u8, cmap=cmap, vmin=0, vmax=255)
        ax.set_title(
            f"{lvl.name} (K = {lvl.k})\n"
            f"Ratio: {lvl.metrics.compression_ratio:.2f}:1 ({lvl.metrics.storage_saved_percent:+.1f}%) | "
            f"PSNR: {psnr_str} | Energy: {lvl.metrics.energy_retained_percent:.2f}%",
            color=pal["text"],
            fontsize=10,
            fontweight="bold",
            pad=8,
        )
        ax.axis("off")

    fig.tight_layout(h_pad=2.2, w_pad=1.5)
    return fig


def plot_rank_one_layers(
    svd_data,
    is_color: bool,
    indices: list[int] | None = None,
    dark: bool = False,
) -> plt.Figure:
    """Visualize the first few individual rank-1 outer product layers σᵢ·uᵢ·vᵢᵀ."""
    pal = _palette(dark)
    if indices is None:
        indices = [0, 1, 2, 3]
    max_r = len(svd_data[1]) if not is_color else len(svd_data[0][1])
    valid_indices = [i for i in indices if i < max_r]

    fig, axes = plt.subplots(1, len(valid_indices), figsize=(3.3 * len(valid_indices), 3.3), facecolor=pal["bg"])
    axes = np.atleast_1d(axes).flatten()

    for ax, i in zip(axes, valid_indices):
        if not is_color:
            U, S, Vt = svd_data
            layer = S[i] * np.outer(U[:, i], Vt[i, :])
            sigma_val = S[i]
            vmin, vmax = np.percentile(layer, [2, 98])
            ax.imshow(layer, cmap="gray", vmin=vmin, vmax=max(vmax, vmin + 1e-6))
        else:
            layers = [S[i] * np.outer(U[:, i], Vt[i, :]) for (U, S, Vt) in svd_data]
            layer = np.mean(layers, axis=0)
            sigma_val = float(np.mean([S[i] for (_, S, _) in svd_data]))
            vmin, vmax = np.percentile(layer, [2, 98])
            ax.imshow(layer, cmap="viridis", vmin=vmin, vmax=max(vmax, vmin + 1e-6))

        ax.set_title(f"Layer {i + 1}\nσ = {sigma_val:.1f}", color=pal["text"], fontsize=10, fontweight="bold")
        ax.axis("off")

    fig.tight_layout(w_pad=1.0)
    return fig
