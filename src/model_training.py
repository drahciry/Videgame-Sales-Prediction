# src/model_training.py

# This module contains functions for training and evaluating the model.

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os

# Import configurations from our config file
from src import config

def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> RandomForestRegressor:
    """
    Trains a RandomForestRegressor model.
    """
    model = RandomForestRegressor(
        n_estimators=config.N_ESTIMATORS,
        random_state=config.RANDOM_STATE,
        n_jobs=config.N_JOBS
    )
    
    print("--- Training RandomForestRegressor model... ---")
    model.fit(X_train, y_train)
    print("--- Model training complete! ---")
    
    return model

def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series):
    """
    Evaluates the model on the test set and prints the metrics.
    """
    # Make predictions (these will be in log scale)
    y_pred_log = model.predict(X_test)

    # Revert the log transformation for both predicted and actual values
    y_pred = np.expm1(y_pred_log)
    y_test_original = np.expm1(y_test)

    # Calculate metrics
    mae = mean_absolute_error(y_test_original, y_pred)
    r2 = r2_score(y_test_original, y_pred)

    print("\n--- Model Evaluation ---")
    print(f"Mean Absolute Error (MAE): {mae:.4f} (milhões de unidades)")
    print(f"R-squared (R²): {r2:.4f}")
    
    # Display a sample of predictions
    comparison_df = pd.DataFrame({'Actual': y_test_original, 'Predicted': y_pred})
    print("\n--- Sample of Predictions vs Actual Values ---")
    print(comparison_df.head(10))

    # Return predictions so they can be used, for example, in visualization
    return y_pred, y_test_original

def save_model(model, path: str):
    """
    Saves the trained model to the specified path using joblib.
    """
    # Ensure the directory exists
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    print(f"\n--- Saving model to {path} ---")
    joblib.dump(model, path)
    print("--- Model saved successfully! ---")

def save_model_columns(columns: list, path: str):
    """
    Saves the list of column names used to train the model.
    This is crucial for ensuring new data for prediction has the same structure.
    """
    print(f"\n--- Saving model columns to {path} ---")
    joblib.dump(columns, path)
    print("--- Model columns saved successfully! ---")
