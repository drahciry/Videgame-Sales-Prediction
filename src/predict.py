# src/predict.py

# This script creates a simple web API to serve our trained model.
# It uses FastAPI, a modern and high-performance web framework for Python.

import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

# --- 1. SETUP ---
# Create the FastAPI app instance
app = FastAPI(title="Video Game Sales Predictor API", version="1.0")

# Load the trained model from the file
# This assumes you have already run your train.py script and the model exists
try:
    model = joblib.load('models/random_forest_regressor.joblib')
    print("--- Model loaded successfully! ---")
except FileNotFoundError:
    print("--- Model file not found. Please run the training script first. ---")
    model = None

# Load the columns used during training to ensure the input is correct
try:
    # A good practice is to save the column list during training
    # For now, we define it here based on our notebook
    model_columns = joblib.load('models/model_columns.joblib') 
    print("--- Model columns loaded successfully! ---")
except FileNotFoundError:
    print("--- Model columns file not found. Please adapt your training script to save it. ---")
    model_columns = [] # This will cause an error if not handled, which is intended.

# --- 2. DEFINE INPUT DATA MODEL ---
# This class defines the structure of the data the user needs to send to the API
class GameFeatures(BaseModel):
    Platform: str = 'Wii'
    Genre: str = 'Sports'
    Year: int = 2006
    Publisher_Cleaned: str = 'Nintendo'
    NA_Sales: float = 41.49
    EU_Sales: float = 29.02
    JP_Sales: float = 3.77

# --- 3. CREATE THE PREDICTION ENDPOINT ---
@app.post("/predict")
def predict_sales(game: GameFeatures):
    """
    Receives game features as input and returns the predicted global sales.
    """
    if not model or not model_columns:
        return {"error": "Model not loaded. Please check the server logs."}
        
    # Convert the input data into a pandas DataFrame
    input_df = pd.DataFrame([game.model_dump()])
    
    # One-hot encode the input data in the same way as the training data
    # The .reindex method ensures we have the exact same columns
    input_encoded = pd.get_dummies(input_df).reindex(columns=model_columns, fill_value=0)
    
    # Make the prediction (the result is in log scale)
    prediction_log = model.predict(input_encoded)
    
    # Revert the log transformation to get the actual sales value
    prediction = np.expm1(prediction_log)
    
    return {"predicted_global_sales_in_millions": round(prediction[0], 2)}

# To run this API:
# 1. Open your terminal in the root of the project.
# 2. Run the command: uvicorn src.predict:app --reload
# 3. Open your browser and go to http://127.0.0.1:8000/docs