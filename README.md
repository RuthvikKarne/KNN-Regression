# Student Performance Prediction (KNN Regression)

This project applies K-Nearest Neighbors (KNN) Regression to predict the math scores of students based on various performance and demographic features.

## Project Description

The repository contains a machine learning pipeline implemented in a Jupyter Notebook (`knnr.ipynb`). It utilizes the `StudentsPerformance.csv` dataset to train a regression model. The primary objective is to predict a continuous variable (`math_score`) by observing other related attributes.

### Key Workflow
1. **Data Preprocessing**: Uses `pandas` to read the CSV file and applies one-hot encoding (`pd.get_dummies(data, drop_first=True)`) to handle categorical variables appropriately.
2. **Feature Scaling**: Implements `StandardScaler` from `scikit-learn` to standardize the independent variables (features), which is an essential step for distance-based algorithms like KNN to perform optimally.
3. **Model Training**: Employs `KNeighborsRegressor` from `scikit-learn` with distance-based weighting, 5 neighbors, and the Minkowski metric to capture the patterns in the data.
4. **Evaluation**: Calculates the Mean Squared Error (MSE) and R-squared (R2) Score to assess the model's predictive accuracy and explanatory power.

## Files in the Repository
- `knnr.ipynb`: The Jupyter Notebook containing the Python code for data loading, preprocessing, model training, and evaluation.
- `StudentsPerformance.csv`: The dataset used to train and test the model.

## Requirements
To run this project, you will need a Python environment with the following libraries:
- `pandas`
- `scikit-learn`
- `jupyter` (to open the notebook)

## Usage
1. Ensure you have the necessary libraries installed:
   ```bash
   pip install pandas scikit-learn jupyter
   ```
2. Open the `knnr.ipynb` notebook using Jupyter Notebook, JupyterLab, or a compatible IDE like VS Code.
3. Run the cells sequentially to execute the data preprocessing, model training, and view the final evaluation metrics (MSE and R2 Score).
