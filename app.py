"""
app.py
------
Image Compression Using Singular Value Decomposition (SVD)
Linear Algebra Essentials — Module 10

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from charts import (
    plot_four_levels_grid,
    plot_quality_vs_k,
    plot_side_by_side_comparison,
    plot_singular_value_distribution,
    plot_storage_vs_k,
)
from education import render_education_page
from sample_assets import generate_sample_image_bytes
from svd_engine import (
    compute_metrics,
    compute_svd,
    encode_image_bytes,
    evaluate_k_sweep,
    extract_submatrix_preview,
    format_bytes,
    get_four_compression_levels,
    load_image_bytes,
    reconstruct_matrix,
)
from ui_components import (
    inject_theme_css,
    render_hero,
    render_kpi_card,
    render_section_title,
)


st.set_page_config(
    page_title="SVD Image Compression Studio",
    page_icon="🧮",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Cached Heavy Computations (makes slider drags instantaneous)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_sample_bytes() -> bytes:
    return generate_sample_image_bytes()


@st.cache_data(show_spinner=False)
def cached_load_and_svd(
    image_bytes: bytes,
    filename: str,
    is_color: bool,
    max_side: int | None,
):
    matrix, info = load_image_bytes(image_bytes, filename, color=is_color, max_side=max_side)
    svd_data = compute_svd(matrix)
    return matrix, info, svd_data


@st.cache_data(show_spinner=False)
def cached_sweep(image_bytes: bytes, filename: str, is_color: bool, max_side: int | None):
    matrix, _, svd_data = cached_load_and_svd(image_bytes, filename, is_color, max_side)
    return evaluate_k_sweep(matrix, svd_data, num_points=26)


@st.cache_data(show_spinner=False)
def cached_four_levels(image_bytes: bytes, filename: str, is_color: bool, max_side: int | None):
    matrix, _, svd_data = cached_load_and_svd(image_bytes, filename, is_color, max_side)
    return get_four_compression_levels(matrix, svd_data)


def set_k_callback(new_k: int) -> None:
    """Callback used by preset K buttons to safely update the shared and slider state."""
    k_int = int(new_k)
    st.session_state["selected_k"] = k_int
    st.session_state["studio_k_slider"] = k_int


def _sync_slider_to_selected(slider_key: str) -> None:
    """Keep the cross-page persistent selected_k in sync with a page's slider."""
    st.session_state["selected_k"] = int(st.session_state[slider_key])


def show_fig(fig) -> None:
    """Render a Matplotlib figure cleanly and free its memory."""
    st.pyplot(fig, width="stretch")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Page 1: Interactive Compression Studio
# ---------------------------------------------------------------------------
def render_studio_page(
    matrix: np.ndarray,
    info,
    svd_data,
    is_color: bool,
    dark: bool,
) -> None:
    render_hero(
        "Image Compression Using Singular Value Decomposition",
        "Upload any JPG or PNG image, adjust rank K in real time, inspect mathematical error, and export your compressed result.",
    )

    m, n = matrix.shape[0], matrix.shape[1]
    max_rank = min(m, n)

    # Maintain a persistent cross-page K value synced with the Studio slider
    if "selected_k" not in st.session_state:
        st.session_state["selected_k"] = min(50, max_rank)
    st.session_state["selected_k"] = max(1, min(int(st.session_state["selected_k"]), max_rank))
    if "studio_k_slider" not in st.session_state:
        st.session_state["studio_k_slider"] = st.session_state["selected_k"]
    else:
        st.session_state["studio_k_slider"] = max(1, min(int(st.session_state["studio_k_slider"]), max_rank))

    # --- Uploaded Image Details ---
    render_section_title("Input Image Properties")
    d1, d2, d3, d4, d5 = st.columns(5)
    with d1:
        render_kpi_card("Image Dimensions", f"{info.width} × {info.height}", f"Matrix: {matrix.shape}")
    with d2:
        render_kpi_card("Resolution", f"{info.megapixels:.2f} MP", f"{info.width * info.height:,} pixels")
    with d3:
        render_kpi_card("Uploaded File Size", format_bytes(info.file_size_bytes), f"Format: {info.original_format}")
    with d4:
        render_kpi_card("Max Rank (r)", f"{max_rank}", f"min({m}, {n})")
    with d5:
        render_kpi_card("Color Mode", "RGB" if is_color else "Grayscale", "3 matrices" if is_color else "1 matrix")

    if info.was_resized:
        st.info(
            f"Original upload was **{info.original_dimensions[0]} × {info.original_dimensions[1]}**. "
            f"Working matrix was resized to **{info.width} × {info.height}** for fast interactive SVD. "
            "You can adjust or disable resizing in the sidebar."
        )

    # --- Interactive K Controls ---
    render_section_title("Select Compression Rank (K)")
    ctrl_left, ctrl_right = st.columns([2.2, 1.3], vertical_alignment="center")
    with ctrl_left:
        k_val = st.slider(
            "Number of singular values to keep (K)",
            min_value=1,
            max_value=max_rank,
            key="studio_k_slider",
            on_change=_sync_slider_to_selected,
            args=("studio_k_slider",),
            help="Lower K = higher compression (more blur). Higher K = closer to the original image.",
        )
    with ctrl_right:
        st.caption("Quick K Presets")
        presets = [p for p in [5, 10, 20, 50, 100] if p <= max_rank]
        if presets:
            p_cols = st.columns(len(presets))
            for col, p in zip(p_cols, presets):
                col.button(
                    f"K={p}",
                    key=f"preset_{p}",
                    on_click=set_k_callback,
                    args=(p,),
                    width="stretch",
                )

    # Reconstruct & compute real metrics
    reconstructed = reconstruct_matrix(svd_data, k_val, is_color)
    metrics = compute_metrics(matrix, reconstructed, svd_data, k_val)
    psnr_display = "∞ dB" if np.isinf(metrics.psnr) else f"{metrics.psnr:.2f} dB"

    # --- Performance KPI Cards ---
    render_section_title("Compression & Quality Summary")
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card(
            "SVD Compression Ratio",
            f"{metrics.compression_ratio:.2f} : 1",
            "Break-even at K = " + str(metrics.break_even_k),
        )
    with k2:
        saved_label = "data reduced" if metrics.storage_saved_percent >= 0 else "expansion (K > break-even)"
        render_kpi_card("Data Reduction", f"{metrics.storage_saved_percent:+.1f}%", saved_label)
    with k3:
        render_kpi_card("Energy Retained", f"{metrics.energy_retained_percent:.2f}%", "Frobenius norm²")
    with k4:
        render_kpi_card("PSNR", psnr_display, f"Quality: {metrics.quality_label}")
    with k5:
        render_kpi_card("MSE / RMSE", f"{metrics.mse:.2f}", f"RMSE: {metrics.rmse:.2f} px")

    if k_val > metrics.break_even_k:
        st.warning(
            f"**Note:** At **K = {k_val}** (above break-even K = {metrics.break_even_k}), "
            "storing the SVD factors requires **more values** than storing the original pixel matrix."
        )

    # --- Side-by-Side Comparison ---
    render_section_title("Original vs. Compressed Comparison")
    view_mode = st.radio(
        "Display layout",
        ["Side-by-side + Error Map", "Side-by-side images only"],
        horizontal=True,
        label_visibility="collapsed",
    )
    show_diff = view_mode == "Side-by-side + Error Map"

    fig_cmp = plot_side_by_side_comparison(
        matrix,
        reconstructed,
        k=k_val,
        ratio=metrics.compression_ratio,
        saved_pct=metrics.storage_saved_percent,
        psnr=metrics.psnr,
        energy_pct=metrics.energy_retained_percent,
        is_color=is_color,
        show_diff=show_diff,
        dark=dark,
    )
    show_fig(fig_cmp)

    # --- Storage Separation + Download Section ---
    render_section_title("SVD Storage vs. Exported File Size & Download")
    dl_col1, dl_col2 = st.columns([1.15, 1.0])

    with dl_col1:
        png_bytes = encode_image_bytes(reconstructed, fmt="PNG")
        jpg_bytes_default = encode_image_bytes(reconstructed, fmt="JPEG", jpeg_quality=92)
        orig_png_bytes = encode_image_bytes(matrix, fmt="PNG")

        st.markdown(
            """
            <div class="info-card">
                <h4>Two Different Ways to Measure "Size"</h4>
                <p>
                    <strong>1. Mathematical SVD Storage</strong> counts the raw numbers in the truncated
                    matrices <code>U_K, Σ_K, Vᵀ_K</code> (what Linear Algebra theory measures).<br>
                    <strong>2. Exported Image File Size</strong> is the actual encoded PNG or JPEG size
                    after image-format codecs compress the reconstructed pixels.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        size_df = pd.DataFrame(
            [
                {
                    "Measurement": "Original Matrix (raw pixels)",
                    "Values / Format": f"{metrics.original_elements:,} values (uint8)",
                    "Size": format_bytes(metrics.original_raw_bytes_u8),
                },
                {
                    "Measurement": f"SVD Factors at K={k_val} (math)",
                    "Values / Format": f"{metrics.compressed_elements:,} values (float32 eq.)",
                    "Size": format_bytes(metrics.svd_float32_bytes),
                },
                {
                    "Measurement": "Original Image (exported PNG)",
                    "Values / Format": "PNG lossless codec",
                    "Size": format_bytes(len(orig_png_bytes)),
                },
                {
                    "Measurement": f"Compressed Image K={k_val} (PNG)",
                    "Values / Format": "PNG lossless codec",
                    "Size": format_bytes(len(png_bytes)),
                },
                {
                    "Measurement": f"Compressed Image K={k_val} (JPEG Q92)",
                    "Values / Format": "JPEG lossy codec",
                    "Size": format_bytes(len(jpg_bytes_default)),
                },
            ]
        )
        st.dataframe(size_df, width="stretch", hide_index=True)

    with dl_col2:
        st.markdown(
            """
            <div class="info-card">
                <h4>Download Reconstructed Image</h4>
                <p>Choose an export format below to download your compressed image immediately.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        export_fmt = st.radio("Export Format", ["PNG", "JPEG"], horizontal=True)
        if export_fmt == "JPEG":
            jpeg_q = st.slider("JPEG Quality", min_value=50, max_value=100, value=92)
            dl_bytes = encode_image_bytes(reconstructed, fmt="JPEG", jpeg_quality=jpeg_q)
            ext, mime = "jpg", "image/jpeg"
        else:
            dl_bytes = png_bytes
            ext, mime = "png", "image/png"

        mode_tag = "rgb" if is_color else "gray"
        filename = f"svd_compressed_{mode_tag}_k{k_val}.{ext}"

        st.metric("Actual Download File Size", format_bytes(len(dl_bytes)))
        st.download_button(
            label=f"⬇️ Download {export_fmt} ({filename})",
            data=dl_bytes,
            file_name=filename,
            mime=mime,
            width="stretch",
            type="primary",
        )


# ---------------------------------------------------------------------------
# Page 2: Four Compression Levels Comparison
# ---------------------------------------------------------------------------
def render_multilevel_page(
    image_bytes: bytes,
    filename: str,
    matrix: np.ndarray,
    is_color: bool,
    max_side: int | None,
    dark: bool,
) -> None:
    render_hero(
        "Multiple Compression Levels Comparison",
        "Compare Very High, High, Medium, and Low SVD compression side by side to observe how rank K impacts visual quality and storage.",
        tag="Multi-Level Lab",
    )

    levels = cached_four_levels(image_bytes, filename, is_color, max_side)

    render_section_title("2 × 2 Visual Comparison Grid")
    fig_grid = plot_four_levels_grid(matrix, levels, is_color=is_color, dark=dark)
    show_fig(fig_grid)

    render_section_title("Detailed Comparison Table")
    rows = []
    for lvl in levels:
        psnr_str = "∞" if np.isinf(lvl.metrics.psnr) else f"{lvl.metrics.psnr:.2f}"
        rows.append(
            {
                "Compression Level": lvl.name,
                "Rank K": lvl.k,
                "SVD Stored Values": f"{lvl.metrics.compressed_elements:,}",
                "SVD Ratio": f"{lvl.metrics.compression_ratio:.2f}:1",
                "Data Saved (%)": f"{lvl.metrics.storage_saved_percent:+.1f}%",
                "MSE": round(lvl.metrics.mse, 2),
                "RMSE": round(lvl.metrics.rmse, 2),
                "PSNR (dB)": psnr_str,
                "Energy (%)": round(lvl.metrics.energy_retained_percent, 2),
                "Quality": lvl.metrics.quality_label,
                "Exported PNG Size": format_bytes(lvl.png_file_bytes),
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    render_section_title("Takeaways for Each Level")
    cols = st.columns(2)
    for idx, lvl in enumerate(levels):
        with cols[idx % 2]:
            st.markdown(
                f"""
                <div class="info-card">
                    <span class="svd-badge">K = {lvl.k} • {lvl.metrics.compression_ratio:.2f}:1</span>
                    <h4 style="margin-top:0.5rem;">{lvl.name}</h4>
                    <p>{lvl.description}</p>
                    <p><strong>PSNR:</strong> {'∞' if np.isinf(lvl.metrics.psnr) else f'{lvl.metrics.psnr:.2f} dB'} &nbsp;|&nbsp;
                       <strong>Energy:</strong> {lvl.metrics.energy_retained_percent:.2f}% &nbsp;|&nbsp;
                       <strong>Saved:</strong> {lvl.metrics.storage_saved_percent:+.1f}%</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Page 3: Mathematical & Performance Analysis
# ---------------------------------------------------------------------------
def render_analysis_page(
    image_bytes: bytes,
    filename: str,
    matrix: np.ndarray,
    svd_data,
    is_color: bool,
    max_side: int | None,
    dark: bool,
) -> None:
    render_hero(
        "Mathematical Decomposition & Performance Analysis",
        "Inspect the exact A = U × Σ × Vᵀ matrix dimensions, numeric previews, singular value spectrum, quality curves, and break-even storage analysis.",
        tag="Math & Analysis",
    )

    m, n = matrix.shape[0], matrix.shape[1]
    r = min(m, n)
    if "selected_k" not in st.session_state:
        st.session_state["selected_k"] = min(50, r)
    st.session_state["selected_k"] = max(1, min(int(st.session_state["selected_k"]), r))
    if "analysis_k_slider" not in st.session_state:
        st.session_state["analysis_k_slider"] = st.session_state["selected_k"]
    else:
        st.session_state["analysis_k_slider"] = max(1, min(int(st.session_state["analysis_k_slider"]), r))
    k_val = st.slider(
        "Highlight Rank K on Analysis Charts",
        min_value=1,
        max_value=r,
        key="analysis_k_slider",
        on_change=_sync_slider_to_selected,
        args=("analysis_k_slider",),
    )

    rec = reconstruct_matrix(svd_data, k_val, is_color)
    met = compute_metrics(matrix, rec, svd_data, k_val)
    sweep = cached_sweep(image_bytes, filename, is_color, max_side)

    # --- Matrix Decomposition Breakdown ---
    render_section_title("SVD Decomposition: A = U × Σ × Vᵀ")
    st.latex(
        rf"A_{{{m} \times {n}}} = U_{{{m} \times {r}}} \times \Sigma_{{{r} \times {r}}} \times V^T_{{{r} \times {n}}}"
    )

    channels_note = " (computed independently for Red, Green, and Blue channels)" if is_color else " (single grayscale matrix)"
    st.caption(f"Economy SVD dimensions for your active image{channels_note}.")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Matrix A", f"{m} × {n}", "Original pixel intensities [0–255]")
    with c2:
        render_kpi_card("Matrix U", f"{m} × {r}", "Left singular vectors (orthonormal)")
    with c3:
        render_kpi_card("Matrix Σ", f"{r} values", f"Top K={k_val} kept ({met.energy_retained_percent:.2f}% energy)")
    with c4:
        render_kpi_card("Matrix Vᵀ", f"{r} × {n}", "Right singular vectors (orthonormal)")

    st.markdown(
        """
        <div class="info-card">
            <h4>What Each Matrix Represents</h4>
            <ul>
                <li><strong>U (Left Singular Vectors):</strong> Orthonormal column patterns capturing vertical structure across the image rows.</li>
                <li><strong>Σ (Singular Values):</strong> Diagonal weights sorted from largest to smallest (σ₁ ≥ σ₂ ≥ … ≥ σᵣ ≥ 0), measuring how much visual energy each layer contributes.</li>
                <li><strong>Vᵀ (Right Singular Vectors Transposed):</strong> Orthonormal row patterns capturing horizontal structure across the image columns.</li>
                <li><strong>Storage Formula:</strong> Full matrix needs <code>m × n</code> numbers; rank-K SVD needs <code>K × (m + n + 1)</code> numbers per channel.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- Expandable Real Numeric Submatrix Previews ---
    with st.expander("Inspect Actual Matrix Entries (Top-Left 5 × 5 Submatrices)"):
        if not is_color:
            A_preview = matrix
            U_mat, S_vec, Vt_mat = svd_data
            Ak_preview = rec
            st.caption("Showing grayscale channel.")
        else:
            ch_choice = st.selectbox("Select Color Channel to Inspect", ["Red", "Green", "Blue"])
            ch_idx = ["Red", "Green", "Blue"].index(ch_choice)
            A_preview = matrix[:, :, ch_idx]
            U_mat, S_vec, Vt_mat = svd_data[ch_idx]
            Ak_preview = rec[:, :, ch_idx]

        p1, p2 = st.columns(2)
        with p1:
            st.markdown("**Original Matrix `A` (top-left 5×5)**")
            st.dataframe(extract_submatrix_preview(A_preview), width="stretch")
            st.markdown("**Matrix `U` (top-left 5×5)**")
            st.dataframe(extract_submatrix_preview(U_mat), width="stretch")
        with p2:
            st.markdown(f"**Reconstructed Matrix `A_{k_val}` (top-left 5×5)**")
            st.dataframe(extract_submatrix_preview(Ak_preview), width="stretch")
            st.markdown("**Matrix `Vᵀ` (top-left 5×5)**")
            st.dataframe(extract_submatrix_preview(Vt_mat), width="stretch")

        st.markdown("**Top 10 Singular Values (`Σ` diagonal entries)**")
        top_n = min(10, len(S_vec))
        s_df = pd.DataFrame(
            {
                "Index (i)": [f"σ_{i + 1}" for i in range(top_n)],
                "Singular Value": np.round(S_vec[:top_n], 3),
                "Individual Energy (%)": np.round((S_vec[:top_n] ** 2) / np.sum(S_vec ** 2) * 100.0, 3),
                "Cumulative Energy (%)": np.round(np.cumsum(S_vec[:top_n] ** 2) / np.sum(S_vec ** 2) * 100.0, 3),
            }
        )
        st.dataframe(s_df, width="stretch", hide_index=True)

    # --- Chart 1: Singular Value Distribution ---
    render_section_title("Singular Value Distribution & Cumulative Energy")
    fig_sv = plot_singular_value_distribution(svd_data, selected_k=k_val, is_color=is_color, dark=dark)
    show_fig(fig_sv)

    # --- Chart 2: K vs Quality ---
    render_section_title("K Value vs. Reconstruction Quality (Real SVD Sweep)")
    fig_q = plot_quality_vs_k(sweep, selected_k=k_val, selected_psnr=met.psnr, selected_mse=met.mse, dark=dark)
    show_fig(fig_q)

    # --- Chart 3: K vs Storage ---
    render_section_title("K Value vs. Mathematical SVD Storage Requirement")
    fig_s = plot_storage_vs_k(
        sweep,
        original_elements=met.original_elements,
        break_even=met.break_even_k,
        selected_k=k_val,
        selected_stored=met.compressed_elements,
        dark=dark,
    )
    show_fig(fig_s)

    # --- Formula Definitions ---
    render_section_title("Metric Definitions")
    f1, f2 = st.columns(2)
    with f1:
        st.markdown(
            """
            <div class="formula-box">
                <strong>Mean Squared Error (MSE):</strong> Average squared pixel difference.<br>
                Lower is better (0 means exact match).
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.latex(r"\text{MSE} = \frac{1}{mn} \sum_{i,j} (A_{ij} - A_{K,ij})^2")
        st.markdown(
            """
            <div class="formula-box">
                <strong>Compression Ratio:</strong> Original matrix values divided by stored SVD factor values.<br>
                Ratio &gt; 1 means true mathematical savings.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.latex(r"\text{CR} = \frac{m \cdot n}{K(m + n + 1)}")
    with f2:
        st.markdown(
            """
            <div class="formula-box">
                <strong>Peak Signal-to-Noise Ratio (PSNR):</strong> Reconstruction fidelity in decibels (dB).<br>
                Higher is better (&gt; 30 dB is generally Good, &gt; 40 dB is Excellent).
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.latex(r"\text{PSNR} = 20 \log_{10}\!\left(\frac{255}{\sqrt{\text{MSE}}}\right)")
        st.markdown(
            """
            <div class="formula-box">
                <strong>Explained Energy (%):</strong> Fraction of squared Frobenius norm preserved by top K singular values.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.latex(r"\text{Energy} = \frac{\sum_{i=1}^{K} \sigma_i^2}{\sum_{i=1}^{r} \sigma_i^2} \times 100")


# ---------------------------------------------------------------------------
# Main Application Shell & Sidebar
# ---------------------------------------------------------------------------
def main() -> None:
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <h3>🧮 SVD Studio</h3>
                <p>Image Compression Dashboard</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        dark_mode = st.toggle("Dark Mode", value=False)
        inject_theme_css(dark_mode)

        page = st.radio(
            "Navigation",
            [
                "Compress Studio",
                "Multi-Level Lab",
                "Math & Analysis",
                "Understanding SVD",
            ],
        )

        st.markdown("---")
        st.markdown("#### 1. Upload Image")
        uploaded = st.file_uploader(
            "Choose JPG, JPEG, or PNG",
            type=["jpg", "jpeg", "png"],
            help="Upload any image to compress using real Singular Value Decomposition.",
        )

        st.markdown("#### 2. Processing Options")
        color_choice = st.radio(
            "Matrix Mode",
            ["Grayscale (1 matrix)", "RGB Color (3 matrices)"],
            index=1,
            help="Grayscale matches textbook A = UΣVᵀ directly; RGB applies SVD to R, G, and B channels separately.",
        )
        is_color = color_choice.startswith("RGB")

        resize_opt = st.selectbox(
            "Max Working Resolution",
            ["800 px (Fast & Crisp)", "512 px (Instant)", "1200 px (High Detail)", "Original Size"],
            index=0,
            help="Resizing very large photos keeps interactive sliders fast without losing clarity.",
        )
        max_side_map = {
            "800 px (Fast & Crisp)": 800,
            "512 px (Instant)": 512,
            "1200 px (High Detail)": 1200,
            "Original Size": None,
        }
        max_side = max_side_map[resize_opt]

        if uploaded is None:
            st.caption("Using built-in demo image. Upload your own JPG/PNG above anytime!")
        else:
            st.success(f"Loaded: {uploaded.name}")

    # Load active image bytes + validate
    if uploaded is not None:
        image_bytes = uploaded.getvalue()
        filename = uploaded.name
    else:
        image_bytes = cached_sample_bytes()
        filename = "sample_demo.png (built-in)"

    try:
        matrix, info, svd_data = cached_load_and_svd(image_bytes, filename, is_color, max_side)
    except ValueError as err:
        st.error(f"**Invalid Image Upload:** {err}")
        st.stop()
    except Exception as exc:
        st.error(f"**Unexpected Error Processing Image:** {exc}")
        st.stop()

    # Route to selected page
    if page == "Compress Studio":
        render_studio_page(matrix, info, svd_data, is_color=is_color, dark=dark_mode)
    elif page == "Multi-Level Lab":
        render_multilevel_page(image_bytes, filename, matrix, is_color=is_color, max_side=max_side, dark=dark_mode)
    elif page == "Math & Analysis":
        render_analysis_page(image_bytes, filename, matrix, svd_data, is_color=is_color, max_side=max_side, dark=dark_mode)
    else:
        render_education_page(svd_data, is_color=is_color, dark=dark_mode)


if __name__ == "__main__":
    main()
