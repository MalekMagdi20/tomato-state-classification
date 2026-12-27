# Tomato State Classification

Classical digital image processing and machine learning pipeline for classifying tomato images into four states (**Unripe**, **Ripe**, **Old**, **Damaged**) without deep learning.

## Project Structure

```text
Tomato State Classification/
├── app.py                        # Streamlit entry point & classical CV/ML pipeline
├── ui.py                         # Minimal native Streamlit UI components
├── requirements.txt              # Python dependencies
├── .streamlit/config.toml        # Streamlit theme & configuration
├── dataset/                      # Tomatoes dataset (7,226 images, 256x256)
├── models/
│   ├── best_model.joblib         # Trained Random Forest model
│   └── model_settings.json       # Selected features, parameters, and CV metrics
├── notebooks/
│   ├── 01_Dataset_Exploration.ipynb
│   ├── 02_Image_Enhancement.ipynb
│   ├── 03_Image_Segmentation.ipynb
│   ├── 04_Morphological_Operations.ipynb
│   ├── 05_Feature_Extraction.ipynb
│   ├── 06_ML_Classification.ipynb
│   └── 07_Evaluation_and_Results.ipynb
└── outputs/                      # Masks, extracted features, visualizations, evaluation tables
```

## Results Summary

- **Model:** Random Forest (`n_estimators=500`, `max_features="sqrt"`, `min_samples_leaf=1`, `class_weight="balanced"`)
- **Features:** 67 syllabus-aligned features (64-bin `4x4x4` 3D RGB Color Histogram via `cv2.calcHist` + 3 uniform 8-level GLCM `d=1` texture descriptors: `contrast`, `homogeneity`, `entropy`) measured strictly inside the cleaned tomato mask
- **5-Fold Cross-Validation Macro F1:** `91.78%` (`92.30%` CV Accuracy)
- **Validation Accuracy (700 images):** `90.86%`
- **Validation Macro F1 (700 images):** `89.51%`

## Installation

Requires Python 3.11 to 3.14 and `pip`.

1. Clone the repository and enter the project directory:

```bash
git clone <repository-url>
cd tomato-state-classification
```

2. Create and activate a virtual environment:

```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

3. Install the project dependencies:

```bash
pip install -r requirements.txt
```

> `requirements.txt` pins `scikit-learn==1.9.1` to match the saved model in `models/best_model.joblib`. To execute the notebooks in `notebooks/`, install `jupyter` or `ipykernel` as well.

## Running the Notebooks

- **Ready out of the box (no dataset required):** `streamlit run app.py`, `06_ML_Classification.ipynb`, and `07_Evaluation_and_Results.ipynb` all run directly on a fresh clone using the saved features and model.
- **Re-running the full pipeline (`01` to `07`):** Because the raw images are excluded via `.gitignore`, place the Kaggle Tomatoes Dataset (`train/` and `val/` folders containing `Unripe`, `Ripe`, `Old`, `Damaged`) inside `dataset/content/ieee-mbl-cls/`, then run Notebooks `01` through `07` in order.

## Running the Streamlit App

With the virtual environment activated, launch the app from the project root:

```bash
streamlit run app.py
```

Or run it directly on Windows without activating `.venv`:

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```
