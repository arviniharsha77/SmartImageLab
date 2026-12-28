# Smart Image Lab

Interactive Linear Algebra web app for **2×2 matrix image transformations**, **SVD low-rank compression**, and **ten syllabus analysis modules**, built with Python (`numpy` + `Pillow`) and a single-file dark UI frontend.

## Features

- **Drag-and-drop image upload** (PNG, JPEG, WebP, BMP up to 12 MB; resized to at most 256 × 256 grayscale) plus a built-in geometric calibration grid sample.
- **Interactive Split Slider & Side-by-Side views** comparing Original, Transformed, and Compressed images.
- **JPEG compression & Custom Target Size (KB)** — shows actual JPEG size, compressed JPEG size, percentage reduction, and automatically fits your target KB by tuning JPEG quality and SVD rank `k`.
- **2×2 Matrix Transformation** presets (Reciprocal, Identity, 90° rotation, Scale × 1.5, Reflection, Singular, or Custom).
- **Singular Values spectrum** and **all 10 Linear Algebra modules**:
  1. Scalars and vectors
  2. Vector spaces, basis, and dimension
  3. Matrix, determinant, and inverse
  4. Linear transformations and rank–nullity
  5. Systems of linear equations (Gaussian elimination, Gauss–Jordan, LU decomposition, Jacobi, Gauss–Seidel)
  6. Eigenvalues and eigenvectors
  7. Theory of equations I (characteristic polynomial & Vieta's formulas)
  8. Theory of equations II (shifted roots)
  9. Reciprocal equations
  10. Singular Value Decomposition (SVD)

## Run Locally

```bash
pip install -r requirements.txt
python backend/server.py
```

On Windows, you can also double-click `RUN_WINDOWS.bat`.

To share on the same Wi-Fi/LAN:

```bash
python backend/server.py --host 0.0.0.0 --no-browser
```

## Deploy to Render (Free 24/7 URL)

1. Push this repository to GitHub.
2. Go to [render.com](https://render.com) → **New** → **Blueprint** (or **Web Service**).
3. Select this repository (`SmartImageLab`).
4. Render automatically detects `render.yaml`, installs `requirements.txt`, and starts `python backend/server.py --host 0.0.0.0 --no-browser` on Render's assigned `PORT`.
