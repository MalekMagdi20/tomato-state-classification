# Tomato State Classification

Classical digital image processing and machine learning pipeline for classifying tomato images into four states (**Unripe**, **Ripe**, **Old**, **Damaged**) without deep learning.

## Project Structure

```text
Tomato State Classification/
├── app.py                        # Streamlit web application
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
- **Features:** 50 features (35 Color + 15 Texture) measured strictly inside the cleaned tomato mask
- **5-Fold Cross-Validation Macro F1:** `94.90%`
- **Validation Accuracy (706 images):** `94.90%`
- **Validation Macro F1 (706 images):** `94.61%` (`94.52%` excluding near-duplicates)

## Running the Streamlit App

From the project root directory:

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```
