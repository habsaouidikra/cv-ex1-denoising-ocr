# Hidden-Word Recovery from Extreme Salt-and-Pepper Noise

> Computer Vision module — Exercise 1

A word is hidden in an image so heavily corrupted by **salt-and-pepper noise** that you can't see it. This project recovers it with **classical image processing only** (no deep learning) and then reads it with **Tesseract OCR**.

**Result:** the hidden word is **`EXAMS`** (won the OCR majority vote with 8 votes).

| Input (noisy) | Output (cropped text sent to OCR) |
|---|---|
| ![original](results/00_original_noisy.png) | ![roi](results/08_roi_crop.png) |

---

## Pipeline

| # | Step | Technique | Purpose |
|---|------|-----------|---------|
| 1 | Noise mask | `0 < pixel < 255` | Ignore pure salt (255) and pepper (0) pixels |
| 2 | Local mean | Normalized (masked) Gaussian convolution | Average only the valid pixels, so the letters show up |
| 3 | Background removal | Subtract a wide Gaussian blur, then percentile stretching (2–98 %) | Remove uneven background and boost contrast |
| 4 | Binarization | Otsu thresholding | Separate text from background automatically |
| 5 | Opening | Elliptical structuring element | Remove small specks |
| 6 | Component filtering | `connectedComponentsWithStats`, area ≥ `MIN_AREA` | Throw away isolated blobs |
| 7–8 | Closing + inversion | Morphological closing, `255 - img` | Fill holes in the letters, black text on white |
| 9 | ROI crop | Keep large components, crop with margin | Give Tesseract a tight single-line image |
| 10 | OCR with voting | Tesseract over 4 σ × 2 kernels × 3 scales × 3 PSM modes, dictionaries off, A–Z/0–9 whitelist | Get a reliable reading from a degraded image |

<details>
<summary><b>Intermediate results (click to expand)</b></summary>

| Step | Image |
|---|---|
| 1. Valid-pixel mask | ![](results/01_valid_pixel_mask.png) |
| 2. Local mean | ![](results/02_local_mean.png) |
| 3. Background removal + stretching | ![](results/03_background_removal_stretching.png) |
| 4. Otsu binarization | ![](results/04_otsu_binarization.png) |
| 5. Opening | ![](results/05_opening.png) |
| 6. Connected components | ![](results/06_connected_components.png) |
| 7–8. Closing + inversion | ![](results/07_closing_final.png) |
| 9. ROI crop | ![](results/08_roi_crop.png) |

</details>

---

## Repository structure

```
.
├── ex1_denoising_ocr.ipynb   # main notebook
├── data/
│   └── exam_ultra_hard.png   # noisy input image
├── results/                  # images of each pipeline step
├── requirements.txt
└── README.md
```

## How to run

### Option A: Google Colab
1. Open `ex1_denoising_ocr.ipynb` in Colab.
2. Run all cells. The first cell installs Tesseract, and a file picker asks for `exam_ultra_hard.png`.

### Option B: Locally
1. Install the **Tesseract OCR engine**:
   - Windows: [UB-Mannheim installer](https://github.com/UB-Mannheim/tesseract/wiki) (add it to your `PATH`)
   - macOS: `brew install tesseract`
   - Linux: `sudo apt install tesseract-ocr`
2. Install the Python dependencies:
   ```bash
   python -m venv venv
   venv\Scripts\activate        # Windows  (macOS/Linux: source venv/bin/activate)
   pip install -r requirements.txt
   ```
3. Open the notebook, **skip the `apt-get` cell**, and run the rest. The image is read from `data/exam_ultra_hard.png`.

## Tunable parameters

| Parameter | Default | Effect |
|---|---|---|
| `SIGMA` | 3.5 | Strength of the masked Gaussian smoothing |
| `BG_SIGMA` | 25 | Scale of the background estimate |
| `MIN_AREA` | 700 | Minimum component area kept (pixels) |
| `K` | 5 | Morphological kernel size |

## Tech stack
Python · OpenCV · NumPy · Matplotlib · Tesseract (pytesseract)
