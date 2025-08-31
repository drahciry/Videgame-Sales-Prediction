
# End-to-End Video Game Sales Prediction

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![Pandas](https://img.shields.io/badge/Pandas-2.x-blue.svg)](https://pandas.pydata.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.x-orange.svg)](https://scikit-learn.org/stable/)
[![FastAPI](https://img.shields.io/badge/FastAPI-black.svg?logo=fastapi)](https://fastapi.tiangolo.com/)
[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](https://choosealicense.com/licenses/mit/)

This repository contains a complete, end-to-end Machine Learning project that predicts global video game sales based on various features. The project showcases the full lifecycle of a data science product, from initial exploratory analysis in a Jupyter Notebook to a refactored, production-ready Python pipeline and a prediction API.

The final `RandomForestRegressor` model achieves an **R² score of ~81%** on the test set, demonstrating strong predictive power.

---

## 🚀 Project Highlights

This project is not just a model, but a demonstration of a professional software engineering workflow applied to a data science problem.

-   **Full ML Pipeline:** The code is structured as a robust and reproducible pipeline that handles data loading, cleaning, feature engineering, model training, evaluation, and serialization.
-   **From Notebook to Production:** The initial analysis and model prototyping were performed in a [Jupyter Notebook](./notebooks/vgsales_analysis.ipynb), and the final logic was refactored into modular Python scripts in the `src/` directory.
-   **Feature Engineering:** Key techniques were used to improve model performance, including log transformation of the skewed target variable (`Global_Sales`) and intelligent handling of high-cardinality categorical features (`Publisher`).
-   **Model Interpretation & Visualization:** The pipeline automatically generates and saves key plots, such as target variable distribution and feature importance, using Matplotlib and Seaborn.
-   **API for Predictions:** A simple yet powerful prediction API is provided using **FastAPI**, allowing the trained model to be easily served and integrated into other applications.

## 📁 Project Structure

The project follows a standard and scalable structure for data science projects, ensuring a clear separation of concerns.

```
.
├── data/
│   ├── processed/         # Cleaned data (not used in this version, but good practice)
│   └── raw/               # The original, unmodified vgsales.csv
├── models/                # Saved outputs: the trained model (.joblib) and its columns
├── notebooks/             # Contains the exploratory analysis notebook
├── reports/
│   └── figures/           # Directory for all generated plots and visualizations
├── src/                   # All refactored Python source code
│   ├── __init__.py
│   ├── config.py          # Central configuration file for paths and parameters
│   ├── data_processing.py # Functions for data loading and preprocessing
│   ├── model_training.py  # Functions for training, evaluating, and saving the model
│   ├── predict.py         # The FastAPI script to serve the model
│   ├── train.py           # The main script to run the entire training pipeline
│   └── visualization.py   # Functions for generating plots
├── .gitignore
├── environment.yml        # Conda environment file for perfect reproducibility
├── LICENSE                # MIT License
└── README.md              # This file
```

## 🔧 Technologies Used

-   **Data Analysis & ML:** Python, Pandas, NumPy, Scikit-learn, XGBoost
-   **Data Visualization:** Matplotlib, Seaborn
-   **API Development:** FastAPI, Uvicorn
-   **Environment Management:** Conda
-   **Serialization:** Joblib

## ⚙️ How to Run

To set up and run this project on your local machine, follow these steps.

### 1. Setup the Environment

First, clone the repository and create the Conda environment using the provided `environment.yml` file. This will install all necessary packages with the correct versions.

```bash
git clone https://github.com/drahciry/Videogame-Sales-Prediction.git
cd Videogame-Sales-Prediction
conda env create -f environment.yml
conda activate game_analysis
```

### 2. Run the Training Pipeline

The main training script will execute the entire pipeline: data processing, model training, evaluation, and saving the final model and visualizations.

Make sure your raw `vgsales.csv` file is in the `data/raw/` directory. Then, run the following command from the **root directory** of the project:

```bash
python -m src.train
```

After running, you will find:
-   The trained model (`random_forest_regressor.joblib`) and its columns (`model_columns.joblib`) inside the `models/` folder.
-   All generated plots (like feature importance) inside the `reports/figures/` folder.

### 3. Run the Prediction API

Once the model is trained, you can serve it using the FastAPI application.

Run the following command from the **root directory**:

```bash
uvicorn src.predict:app --reload
```

The API will be running locally. You can access the interactive documentation (powered by Swagger UI) by opening your browser and navigating to:

**http://127.0.0.1:8000/docs**

From there, you can test the `/predict` endpoint by providing new game data in JSON format and getting real-time sales predictions.

## 👤 Author

-   **Richard Gonçalves Albino** - [GitHub](https://github.com/drahciry) | [LinkedIn](https://www.linkedin.com/in/drahciry)