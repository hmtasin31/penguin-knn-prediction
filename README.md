# Penguin Species Prediction

A Machine Learning web application that predicts penguin species using the **K-Nearest Neighbors (KNN)** classification algorithm. The trained model is deployed through a Streamlit web app.

## Live Demo

[Open Penguin Species Prediction App](https://penguin-knn-tasin.streamlit.app/)

## Project Overview

The application predicts a penguin's species from four physical measurements:

- Bill Length (mm)
- Bill Depth (mm)
- Flipper Length (mm)
- Body Mass (g)

It classifies penguins into three species:

- Adelie
- Chinstrap
- Gentoo

## Machine Learning Model

- **Algorithm:** K-Nearest Neighbors (KNN)
- **Number of Neighbors (K):** 5
- **Task:** Multi-class classification
- **Preprocessing:** Median imputation and StandardScaler

## Project Files

- `analysis (1).ipynb` — data analysis, model training, and experimentation
- `model.pkl` — saved trained model used by the app
- `app.py` — Streamlit application
- `requirements.txt` — Python dependencies

## Run Locally

1. Clone the repository:

   ```bash
   git clone https://github.com/hmtasin31/penguin-knn-prediction.git
   ```

2. Navigate to the project directory:

   ```bash
   cd penguin-knn-prediction
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the Streamlit application:

   ```bash
   streamlit run app.py
   ```

## Built With

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Seaborn
- Jupyter Notebook

## Author

**Hanjala Mahmud Tasin**

[GitHub Profile](https://github.com/hmtasin31)
