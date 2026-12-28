# Image Compression Using Singular Value Decomposition (SVD)

**Subject:** Linear Algebra Essentials  
**Module:** Module 10 – Singular Value Decomposition and Applications  

An interactive, professional **Streamlit** dashboard demonstrating real mathematical image compression using Singular Value Decomposition ($A = U \Sigma V^T$) implemented with NumPy, Matplotlib, and Pillow.

---

## Features
- **Modern Dashboard UI:** Sidebar navigation, custom Light & Dark themes, KPI cards, interactive sliders, and preset buttons (`K = 5, 10, 20, 50, 100`).
- **Image Upload & Validation:** Supports `JPG`, `JPEG`, and `PNG` with error handling for corrupt/empty files, EXIF orientation correction, and metadata display (dimensions, matrix shape, megapixels, uploaded file size).
- **Real SVD Implementation:** Economy SVD via `np.linalg.svd(matrix, full_matrices=False)` for both **Grayscale** (1 matrix) and **RGB Color** (3 matrices).
- **Original vs. Compressed Comparison:** Side-by-side comparison plus an optional **Absolute Error Heatmap** (`|A - A_K|`).
- **Multi-Level Compression Lab:** Automatic 2×2 comparison and metrics table for **Very High**, **High**, **Medium**, and **Low** compression levels.
- **Mathematical & Performance Analysis:** Exact `U`, `Σ`, `Vᵀ` dimensions, expandable `5×5` numeric matrix previews, top singular values table, singular value spectrum, cumulative explained energy curve, `K vs PSNR/MSE`, and `K vs Storage` with break-even line.
- **Clear Storage Separation:** Distinguishes **Mathematical SVD Storage** (`K(m + n + 1)` raw factor values) from **Exported PNG/JPEG File Size**.
- **Export / Download:** Download the reconstructed image in **PNG** or **JPEG** (with adjustable JPEG quality).
- **Educational Section ("Understanding SVD"):** Student-friendly explanations, Eckart–Young theorem, live rank-1 outer product layer visualizer ($\sigma_i u_i v_i^T$), and viva Q&A cards.

---

## Project Structure

```text
maths project/
├── app.py               # Main Streamlit dashboard (navigation, caching, pages)
├── svd_engine.py        # Core SVD math, reconstruction, metrics & storage calculations
├── charts.py            # Theme-aware Matplotlib visualizations
├── ui_components.py     # Custom Light/Dark CSS theme and KPI card components
├── education.py         # "Understanding SVD" educational page & viva Q&A
├── sample_assets.py     # Built-in geometric demo image generator (PNG bytes)
├── requirements.txt     # Python dependencies
└── README.md            # Project documentation
```

---

## Setup & Running Locally

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Launch the Dashboard
```powershell
streamlit run app.py
```

The app opens automatically in your browser at `http://localhost:8501`.

---

## Mathematical Summary

For an $m \times n$ image matrix $A$ with $r = \min(m, n)$:

$$A = U \Sigma V^T$$

Keeping the top $K$ singular values gives the optimal rank-$K$ approximation:

$$A_K = U_{:,1:K} \, \Sigma_{1:K,1:K} \, V^T_{1:K,:}$$

| Metric | Formula | Interpretation |
|---|---|---|
| **Original Values** | $m \cdot n$ (×3 for RGB) | Raw pixel matrix entries |
| **SVD Factor Values** | $K(m + n + 1)$ (×3 for RGB) | Truncated `U_K`, `Σ_K`, `Vᵀ_K` entries |
| **Compression Ratio** | $\frac{m \cdot n}{K(m + n + 1)}$ | `> 1` means mathematical savings |
| **Break-even Rank** | $\lfloor \frac{mn}{m+n+1} \rfloor$ | Max `K` with ratio `≥ 1` |
| **MSE** | $\frac{1}{mn}\sum (A - A_K)^2$ | Lower is better (`0` = exact) |
| **PSNR (dB)** | $20 \log_{10}(255 / \sqrt{\text{MSE}})$ | Higher is better (`> 30 dB` = Good) |
| **Energy Retained (%)** | $\frac{\sum_{i=1}^{K}\sigma_i^2}{\sum_{i=1}^{r}\sigma_i^2}\times 100$ | Fraction of squared Frobenius norm kept |
