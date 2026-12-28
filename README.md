

# 🌍 GeoAI – Sri Lanka
### GIS, Remote Sensing & Machine Learning for Disaster Risk Analysis

GeoAI – Sri Lanka is an interactive geospatial web application that integrates Geographic Information Systems (GIS), Remote Sensing, and Machine Learning to explore flood and landslide hazards in Sri Lanka.

The platform combines geospatial datasets, environmental predictors, machine learning models, interactive maps, and a local AI research assistant to support disaster-related spatial analysis.

## 🚀 Project Overview

The main objectives of this project are to:

- Explore flood and landslide hazard information in Sri Lanka.
- Integrate satellite-derived and geospatial datasets.
- Apply GIS and spatial analysis techniques.
- Develop Machine Learning models for flood and landslide classification.
- Visualize model results through interactive dashboards.
- Provide an AI-assisted interface for exploring project information.

## ✨ Key Features

### 1. Main GeoAI Website
- Interactive Sri Lanka map.
- Geospatial data visualization.
- Flood and landslide raster layers.
- District-level spatial exploration.

### 2. Flood Machine Learning Dashboard
- Flood Random Forest classification model.
- Model performance metrics.
- Feature importance visualization.
- Model evaluation results.

### 3. Landslide Machine Learning Dashboard
- Landslide Random Forest classification model.
- Model performance metrics.
- Feature importance visualization.
- Model evaluation results.

### 4. GeoAI AI Assistant
- Local research assistant.
- Answers questions about project datasets.
- Provides Flood and Landslide model information.
- Displays model performance and feature importance.
- Compares Flood and Landslide model results.

### 5. Model Comparison
- Compares Accuracy, Precision, Recall, F1-score, and ROC-AUC.
- Provides an overview of both classification models.

## 🧠 Machine Learning Models

Two Random Forest classification models were developed.

**Flood Model**

Predictors:
- Elevation
- Slope
- River Distance
- Rainfall

Training dataset: 16,083 samples.

Validation: Spatial GroupShuffleSplit.

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 87.42% |
| Balanced Accuracy | 62.60% |
| Precision | 35.51% |
| Recall | 31.58% |
| F1-score | 33.43% |
| ROC-AUC | 77.46% |

**Landslide Model**

Predictors:
- Elevation
- Slope
- River Distance

Training dataset: 3,660 samples.

Validation: Spatial GroupShuffleSplit.

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 60.09% |
| Balanced Accuracy | 59.64% |
| Precision | 53.73% |
| Recall | 56.25% |
| F1-score | 54.96% |
| ROC-AUC | 62.19% |

**Note:** The two models use different datasets and label definitions. Their performance scores should not be interpreted as a direct comparison of predictive quality.

## 🗺️ Data Sources

The project integrates several geospatial and environmental datasets, including:

- **UNESCO:** Ditwah-related flood and landslide raster data.
- **Copernicus:** Digital Elevation Model (DEM).
- **HydroRIVERS:** River network data.
- **CHIRPS:** Monthly precipitation data.
- **Sri Lanka NSDI:** Landslide inventory and hazard polygon data.
- **Sri Lanka District Boundaries:** Administrative boundary data.

## 🛠️ Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Rasterio
- GeoPandas
- Folium
- Plotly
- Joblib
- GIS and Remote Sensing

## 📂 Project Structure

```text
GeoAI-Sri-Lanka-Exhibition/
│
├── app.py
│
├── pages/
│   ├── 02_GeoAI_AI_Assistant.py
│   ├── 03_Flood_ML_Dashboard.py
│   └── 04_Landslide_ML_Dashboard.py
│
├── data/
│   ├── raw/
│   └── processed/
│       └── ml_training/
│           └── results/
│
├── ml/
│   └── models/
│       ├── flood_random_forest.joblib
│       └── landslide_random_forest.joblib
│
└── README.md
```

## ⚙️ Installation and Setup

**1. Clone the repository**

```bash
git clone <YOUR_REPOSITORY_URL>
cd GeoAI-Sri-Lanka-Exhibition
```

**2. Create a virtual environment**

```bash
python -m venv .venv
```

**3. Activate the environment**

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

**4. Install dependencies**

```bash
pip install -r requirements.txt
```

**5. Run the application**

```bash
streamlit run app.py
```

The application will open in your default web browser.

## ⚠️ Limitations

- The models are experimental research classification models.
- The Flood model is not a real-time flood forecasting system.
- The Landslide model uses historical landslide polygons and NSDI low-hazard proxy polygons. The negative samples are not independently verified absence records.
- Model performance depends on the quality, coverage, and limitations of the available datasets.
- Spatial validation reduces direct spatial overlap between training and testing groups but does not eliminate all spatial autocorrelation.
- The platform is not an official disaster warning or emergency decision-making system.

## 🔮 Future Improvements

- Integrate additional environmental predictors.
- Improve model validation and generalization.
- Explore advanced Machine Learning and Deep Learning methods.
- Develop more detailed spatial risk assessments.
- Improve interactive mapping and visualization.
- Expand the AI Assistant with additional analytical capabilities.

## 👩‍💻 Project Purpose

This project demonstrates the practical integration of GIS, Remote Sensing, Python programming, and Machine Learning for geospatial disaster risk analysis in Sri Lanka.

**GeoAI – Sri Lanka | GIS + Remote Sensing + Artificial Intelligence**