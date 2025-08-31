# src/visualization.py

# This module contains functions for creating and saving plots.

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Import configurations from our config file
from src import config

def plot_sales_distribution(df: pd.DataFrame):
    """
    Plots and saves the distribution of Global_Sales before and after log transformation.
    """
    plt.figure(figsize=(14, 6))

    # Plot original distribution
    plt.subplot(1, 2, 1)
    sns.histplot(df[config.TARGET], bins=50, kde=True)
    plt.title('Original Distribution of Global Sales')
    plt.xlabel('Global Sales (in millions)')
    plt.ylabel('Frequency')

    # Plot log-transformed distribution
    plt.subplot(1, 2, 2)
    sns.histplot(df[config.TARGET_LOG], bins=50, kde=True)
    plt.title('Log-Transformed Distribution of Global Sales')
    plt.xlabel('Log(1 + Global Sales)')
    plt.ylabel('Frequency')

    plt.suptitle('Comparison of Target Variable Distribution', fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    # Save the figure
    figure_path = config.FIGURES_DIR / 'target_distribution.png'
    plt.savefig(figure_path)
    print(f"--- Target distribution plot saved to {figure_path} ---")
    plt.close() # Close the plot to free up memory

def plot_feature_importance(model, feature_names: list):
    """
    Plots and saves the top 15 most important features from the trained model.
    """
    importances = model.feature_importances_
    feature_importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)

    plt.figure(figsize=(12, 8))
    sns.barplot(x='importance', y='feature', data=feature_importance_df.head(15), palette='viridis')
    plt.title('Top 15 Most Important Features')
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    plt.tight_layout()

    # Save the figure
    figure_path = config.FIGURES_DIR / 'feature_importance.png'
    plt.savefig(figure_path)
    print(f"--- Feature importance plot saved to {figure_path} ---")
    plt.close()

def plot_actual_vs_predicted(y_true: np.ndarray, y_pred: np.ndarray):
    """
    Creates a scatter plot of actual vs. predicted values to visualize model errors.
    """
    plt.figure(figsize=(10, 10))
    sns.scatterplot(x=y_true, y=y_pred, alpha=0.5)
    
    # Add a reference line (y=x), where perfect predictions would lie
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([0, max_val], [0, max_val], color='red', linestyle='--', lw=2)
    
    plt.title('Actual vs. Predicted Global Sales')
    plt.xlabel('Actual Sales (in millions)')
    plt.ylabel('Predicted Sales (in millions)')
    plt.axis('equal') # Ensure the scale is the same on both axes
    plt.grid(True)
    plt.tight_layout()

    # Save the figure
    figure_path = config.FIGURES_DIR / 'actual_vs_predicted.png'
    plt.savefig(figure_path)
    print(f"--- Actual vs. Predicted plot saved to {figure_path} ---")
    plt.close()
