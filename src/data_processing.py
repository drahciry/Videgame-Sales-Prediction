# src/data_processing.py

# This module contains functions for loading and processing the data.

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Import configurations from our config file
from src import config

def load_data(path: str) -> pd.DataFrame:
    """Loads the raw CSV data from the specified path."""
    return pd.read_csv(path, sep=';')

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies all the cleaning and feature engineering steps to the raw dataframe.
    """
    # Create a copy to avoid SettingWithCopyWarning
    df = df.copy()

    # --- Basic Cleaning ---
    df.dropna(inplace=True)
    df['Year'] = df['Year'].astype(int)
    df = df.drop(columns=['Rank', 'Name'])

    # --- Feature Engineering ---
    top_publishers = df['Publisher'].value_counts().nlargest(20).index
    df['Publisher_Cleaned'] = df['Publisher'].where(df['Publisher'].isin(top_publishers), 'Other')
    
    # --- Target Transformation ---
    df[config.TARGET_LOG] = np.log1p(df[config.TARGET])

    return df

def create_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Separates the dataframe into features (X) and target (y) and applies one-hot encoding.
    """
    X = df[config.FEATURES]
    y = df[config.TARGET_LOG]

    X_encoded = pd.get_dummies(X, columns=config.CATEGORICAL_FEATURES, drop_first=True)
    
    return X_encoded, y

def split_data(X: pd.DataFrame, y: pd.Series) -> tuple:
    """
    Splits the data into training and testing sets.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE
    )
    return X_train, X_test, y_train, y_test