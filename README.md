# 🌾 Crop Recommendation System

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://crop-recommendation-system-ccznube4yfwhluixvdjdc9.streamlit.app/)

An ML app that recommends the best crop to grow based on soil and weather conditions.

**🔗 Live Demo:** [https://crop-recommendation-system-ccznube4yfwhluixvdjdc9.streamlit.app/](https://crop-recommendation-system-ccznube4yfwhluixvdjdc9.streamlit.app/)

## Features
- Predicts the best crop from 22 crops
- Shows **Top-3 recommendations with confidence %**
- Inputs: Nitrogen, Phosphorus, Potassium, Temperature, Humidity, Soil pH, Rainfall

## Model Comparison
| Model | Test Accuracy |
|---|---|
| Logistic Regression | 97.27% |
| XGBoost | 98.64% |
| **Random Forest** | **99.55%** |

5-fold cross-validation mean accuracy: **99.45%**

## Tech Stack
Python, Pandas, NumPy, Scikit-learn, XGBoost, Matplotlib, Seaborn, Streamlit

## Dataset
[Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) (2200 samples, 22 crops, 7 features)

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Note
The dataset is clean and well separated, so accuracy is very high. Real-world field data would be noisier.
