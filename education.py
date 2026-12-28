"""
education.py
------------
Educational section ("Understanding SVD") designed for college-level
Linear Algebra Essentials (Module 10) explanations and viva preparation.
"""

from __future__ import annotations

import streamlit as st
from charts import plot_rank_one_layers
from ui_components import render_hero, render_section_title


def render_education_page(svd_data, is_color: bool, dark: bool) -> None:
    render_hero(
        "Understanding Singular Value Decomposition (SVD)",
        "A clear, college-ready guide to the mathematics behind image compression — ideal for study and presentation.",
        tag="Educational Guide",
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            <div class="info-card">
                <h4>1. What is Singular Value Decomposition?</h4>
                <p>
                    Singular Value Decomposition (SVD) is a fundamental matrix factorization technique in
                    Linear Algebra. It decomposes <strong>any</strong> real matrix <em>A</em> (even rectangular
                    or non-invertible matrices) into three simpler, structured matrices:
                </p>
                <p><strong>A = U &times; &Sigma; &times; V<sup>T</sup></strong></p>
                <p>
                    Unlike eigendecomposition (which only works on square matrices), SVD works on
                    <strong>every</strong> image size — landscape, portrait, or square.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="info-card">
                <h4>3. How Does SVD Work?</h4>
                <p>Every matrix transformation can be thought of as three geometric steps:</p>
                <ul>
                    <li><strong>V<sup>T</sup> (Rotation / Alignment):</strong> Finds the best orthogonal input directions.</li>
                    <li><strong>&Sigma; (Scaling):</strong> Stretches or shrinks each direction by its singular value <em>&sigma;<sub>i</sub></em>.</li>
                    <li><strong>U (Rotation / Orientation):</strong> Maps those scaled directions into the output space.</li>
                </ul>
                <p>
                    Singular values are automatically sorted from largest to smallest:
                    <strong>&sigma;<sub>1</sub> &ge; &sigma;<sub>2</sub> &ge; &hellip; &ge; &sigma;<sub>r</sub> &ge; 0</strong>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="info-card">
                <h4>2. Why is SVD Needed?</h4>
                <p>
                    Real-world data — including photographs, audio, and user-rating tables — contains a lot of
                    <strong>redundancy</strong>. Neighboring pixels often have very similar brightness and color.
                </p>
                <p>
                    SVD separates the <strong>essential structure</strong> (large singular values) from
                    <strong>minor details and noise</strong> (tiny singular values), allowing us to keep what
                    matters most and discard the rest efficiently.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="info-card">
                <h4>4. Relationship Between SVD and Matrices</h4>
                <ul>
                    <li><strong>U</strong> contains the orthonormal eigenvectors of <strong>A A<sup>T</sup></strong>.</li>
                    <li><strong>V</strong> contains the orthonormal eigenvectors of <strong>A<sup>T</sup> A</strong>.</li>
                    <li>The singular values are the square roots of the non-zero eigenvalues: <strong>&sigma;<sub>i</sub> = &radic;&lambda;<sub>i</sub></strong>.</li>
                    <li>The number of non-zero singular values equals the exact <strong>rank</strong> of matrix <em>A</em>.</li>
                    <li>The squared Frobenius norm equals the sum of squared singular values: <strong>&Vert;A&Vert;<sub>F</sub><sup>2</sup> = &Sigma;&sigma;<sub>i</sub><sup>2</sup></strong>.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_section_title("Core Formula & Eckart–Young Theorem")
    st.latex(r"A = U \Sigma V^T = \sum_{i=1}^{r} \sigma_i \, u_i v_i^T \quad \xrightarrow{\text{keep top } K} \quad A_K = \sum_{i=1}^{K} \sigma_i \, u_i v_i^T")
    st.info(
        "**Eckart–Young–Mirsky Theorem:** Among all possible matrices of rank *K*, the truncated SVD matrix "
        "**A_K** achieves the **smallest possible approximation error** (in both Frobenius norm and MSE)."
    )

    col3, col4 = st.columns(2)
    with col3:
        st.markdown(
            """
            <div class="info-card">
                <h4>5. Dimensionality Reduction with SVD</h4>
                <p>
                    Instead of storing a full <em>m &times; n</em> matrix, keeping only the top <em>K</em>
                    singular triplets reduces storage to <strong>K(m + n + 1)</strong> values.
                </p>
                <p>
                    This projects high-dimensional data into a lower-dimensional <em>rank-K</em> subspace
                    while preserving the maximum possible variance (energy).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            """
            <div class="info-card">
                <h4>6. Real-World Applications of SVD</h4>
                <ul>
                    <li><strong>Image &amp; Signal Compression:</strong> Low-rank approximation of media.</li>
                    <li><strong>Principal Component Analysis (PCA):</strong> Feature reduction in Machine Learning.</li>
                    <li><strong>Recommender Systems:</strong> Predicting movie/product ratings (e.g., Netflix Prize).</li>
                    <li><strong>Noise Reduction:</strong> Dropping small singular values representing random noise.</li>
                    <li><strong>Natural Language Processing:</strong> Latent Semantic Analysis (LSA) for topic discovery.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="info-card">
            <h4>7. How SVD Compresses Your Image (Step-by-Step)</h4>
            <ol>
                <li><strong>Convert Image to Matrix:</strong> Grayscale gives one <em>m &times; n</em> matrix; RGB color gives three matrices (R, G, B).</li>
                <li><strong>Decompose via NumPy:</strong> Compute <code>U, S, Vt = np.linalg.svd(A, full_matrices=False)</code>.</li>
                <li><strong>Truncate to Rank K:</strong> Keep only the first <em>K</em> columns of <em>U</em>, top <em>K</em> singular values, and first <em>K</em> rows of <em>V<sup>T</sup></em>.</li>
                <li><strong>Reconstruct:</strong> Multiply <code>(U[:, :K] * S[:K]) @ Vt[:K, :]</code> and clip values back to <code>[0, 255]</code>.</li>
                <li><strong>Evaluate Trade-off:</strong> Measure SVD storage savings alongside MSE, RMSE, PSNR, and explained energy.</li>
            </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_section_title("Live Visual Demo: First 4 Rank-1 Layers (σᵢ uᵢ vᵢᵀ)")
    st.caption(
        "SVD literally builds your current image by adding together rank-1 patterns, starting from the "
        "strongest global pattern (Layer 1) down to finer details."
    )
    import matplotlib.pyplot as plt
    fig_layers = plot_rank_one_layers(svd_data, is_color=is_color, indices=[0, 1, 2, 3], dark=dark)
    st.pyplot(fig_layers, width="stretch")
    plt.close(fig_layers)

    render_section_title("Quick Viva Questions & Answers")
    with st.expander("Why is SVD compression called 'lossy' compression?"):
        st.write(
            "Because singular values from index K+1 to r are discarded permanently. You get a very close "
            "approximation, but the exact original pixels cannot be recovered unless K equals the full rank."
        )
    with st.expander("Why is the compression ratio less than 1 when K is too large?"):
        st.write(
            "Storing the truncated factors requires K(m + n + 1) numbers. Once K exceeds m·n / (m + n + 1), "
            "the factors take more space than storing the original m × n image matrix directly."
        )
    with st.expander("What is the difference between SVD storage and PNG/JPEG file size?"):
        st.write(
            "Mathematical SVD storage counts the raw numbers in U_K, Σ_K, and Vᵀ_K. "
            "Exported PNG and JPEG file sizes also apply extra compression codecs (deflate lossless coding "
            "for PNG, DCT quantization + Huffman coding for JPEG)."
        )
    with st.expander("What does PSNR measure, and what is a good value?"):
        st.write(
            "PSNR (Peak Signal-to-Noise Ratio) measures reconstruction fidelity in decibels (dB) on a "
            "logarithmic scale. Higher is better: values above 30 dB generally look good to the human eye, "
            "and values above 40 dB are considered excellent."
        )
