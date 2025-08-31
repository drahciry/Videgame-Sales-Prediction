# src/config.py

# This file contains all the configuration variables for the project.

from pathlib import Path

# --- PATHS ---
# It goes up two levels from the current file's directory (src -> root)
# Using pathlib for a more modern and robust way to handle paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
RAW_DATA_PATH = DATA_DIR / 'raw' / 'vgsales.csv'
PROCESSED_DATA_PATH = DATA_DIR / 'processed' / 'vgsales_processed.csv'
MODELS_DIR = PROJECT_ROOT / 'models'
FINAL_MODEL_PATH = MODELS_DIR / 'random_forest_regressor.joblib'
MODEL_COLUMNS_PATH = MODELS_DIR / 'model_columns.joblib'
REPORTS_DIR = PROJECT_ROOT / 'reports'
FIGURES_DIR = REPORTS_DIR / 'figures'

# --- DATA PROCESSING ---
# The columns we will use as features (predictors)
FEATURES = ['Platform', 'Genre', 'Year', 'Publisher_Cleaned', 'NA_Sales', 'EU_Sales', 'JP_Sales']

# The column we want to predict
TARGET = 'Global_Sales'
TARGET_LOG = 'Global_Sales_Log' # The log-transformed version

# Columns that are categorical and need one-hot encoding
CATEGORICAL_FEATURES = ['Platform', 'Genre', 'Publisher_Cleaned']

# --- MODEL TRAINING ---
# The proportion of data to be used for testing
TEST_SIZE = 0.2

# A random state for reproducibility of the train-test split and model training
RANDOM_STATE = 42

# Hyperparameters for the RandomForestRegressor model
N_ESTIMATORS = 100
N_JOBS = -1