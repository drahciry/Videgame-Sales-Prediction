# src/train.py

# This is the main script that orchestrates the entire ML pipeline.

# Import configurations from our config file
from src import config

# Import functions from our custom modules
from src.data_processing import load_data, preprocess_data, create_features_and_target, split_data
from src.model_training import train_model, evaluate_model, save_model, save_model_columns
from src.visualization import plot_sales_distribution, plot_feature_importance, plot_actual_vs_predicted

def run_pipeline():
    """
    Executes the full data processing and model training pipeline.
    """
    # Create output directories if they don't exist
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    # --- Data Processing ---
    # 1. Load raw data
    raw_df = load_data(config.RAW_DATA_PATH)
    
    # 2. Preprocess data (cleaning, feature engineering)
    processed_df = preprocess_data(raw_df)
    
    # --- Visualization (Step 1) ---
    # Visualize the target variable's distribution before and after transformation
    plot_sales_distribution(processed_df)
    
    # 3. Create features (X) and target (y)
    X_encoded, y = create_features_and_target(processed_df)
    
    # 4. Split data into training and testing sets
    X_train, X_test, y_train, y_test = split_data(X_encoded, y)
    
    # --- Model Training & Evaluation ---
    # 5. Train the model
    model = train_model(X_train, y_train)
    
    # 6. Evaluate the model and get predictions
    y_pred, y_test_original = evaluate_model(model, X_test, y_test)
    
    # --- Visualization (Step 2) ---
    # Visualize the results of our model
    plot_feature_importance(model, X_train.columns)
    plot_actual_vs_predicted(y_test_original, y_pred)
    
    # 7. Save the final trained model and its columns
    save_model(model, config.FINAL_MODEL_PATH)
    save_model_columns(X_train.columns, config.MODEL_COLUMNS_PATH)

if __name__ == '__main__':
    # This block ensures the pipeline runs only when the script is executed directly
    run_pipeline()