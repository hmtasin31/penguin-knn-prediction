# Penguin Species Prediction

A machine learning web application that predicts penguin species using the **K-Nearest Neighbors (KNN)** classification algorithm. The model is served through a Streamlit web app.

## Live Demo

🚀 **[Open the Live App](https://tasin-penguin-predictor.streamlit.app/)**

## Project Overview

The app takes four penguin measurements and predicts the species:

- Bill length (mm)
- Bill depth (mm)
- Flipper length (mm)
- Body mass (g)

## Model

- **Algorithm:** K-Nearest Neighbors (KNN)
- **Number of neighbors:** 5
- **Task:** Multi-class classification

## Project Files

- `analysis.ipynb` — data analysis, model training, and experimentation
- `model.pkl` — saved trained model used by the app
- `app.py` — Streamlit application
- `requirements.txt` — Python dependencies

## Run Locally

1. Clone this repository:
   ```bash
   git clone https://github.com/hmtasin31/penguin-knn-prediction.git
   cd penguin-knn-prediction
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Start the app:
   ```bash
   streamlit run app.py
   ```

## Screenshot

![Penguin Species Prediction App](screenshot.png)

## Built With

- Python
- Pandas
- Scikit-learn
- Streamlit
- Jupyter Notebook
