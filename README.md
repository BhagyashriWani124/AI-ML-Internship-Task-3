# AI/ML Internship Task 3: Model Validation, Overfitting Control & Hyperparameter Tuning

**Author:** Bhagyashri Ganesh Wani

## Project Overview

This project focuses on evaluating machine learning models, identifying and controlling overfitting, applying cross-validation, and optimizing model hyperparameters using GridSearchCV.

The California Housing dataset is used to predict house prices. Linear Regression and Decision Tree Regression models are trained and evaluated to understand their performance and generalization ability.

## Objectives

- Understand overfitting and its impact on model performance.
- Evaluate models using training and testing datasets.
- Apply 5-Fold Cross-Validation.
- Control overfitting using Decision Tree hyperparameters.
- Perform hyperparameter tuning using GridSearchCV.
- Compare machine learning models using RMSE and R².
- Save and reuse the trained model.

## Technologies and Libraries

- Python 3.12
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
- Joblib

## Dataset

**California Housing Dataset**

The dataset contains 20,640 observations and 8 input features. The target variable represents the median house value in California districts.

Dataset features include:
- Median Income
- Housing Median Age
- Average Rooms
- Average Bedrooms
- Population
- Average Occupancy
- Latitude
- Longitude

The target variable is `HousePrice`.

## Project Methodology

1. Loaded and explored the California Housing dataset.
2. Divided the dataset into training (80%) and testing (20%) sets.
3. Trained an unrestricted Decision Tree to identify overfitting.
4. Controlled overfitting using `max_depth`, `min_samples_split`, and `min_samples_leaf`.
5. Evaluated the controlled model using 5-Fold Cross-Validation.
6. Applied GridSearchCV to find suitable hyperparameters.
7. Trained and evaluated Linear Regression as a baseline.
8. Compared model performance using RMSE and R².
9. Selected and saved the final model using Joblib.
10. Loaded the saved model and tested predictions on unseen observations.

## Model Comparison Results

| Model | Training RMSE | Testing RMSE | Training R² | Testing R² |
|---|---:|---:|---:|---:|
| Linear Regression | 0.7197 | 0.7456 | 0.6126 | 0.5758 |
| Unrestricted Decision Tree | 0.0000 | 0.7030 | 1.0000 | 0.6228 |
| Controlled Decision Tree | 0.4879 | 0.6390 | 0.8219 | 0.6884 |
| Optimized Decision Tree | 0.4866 | 0.6391 | 0.8229 | 0.6883 |

## Cross-Validation Results

The controlled Decision Tree was evaluated using 5-Fold Cross-Validation.

- Mean R² Score: 0.7100
- Standard Deviation: 0.0075

The low standard deviation indicates consistent performance across the five validation folds.

## Hyperparameter Tuning Results

GridSearchCV tested 36 hyperparameter combinations using 5-Fold Cross-Validation, resulting in 180 model fits.

**Best hyperparameters:**
- `max_depth = 10`
- `min_samples_split = 2`
- `min_samples_leaf = 4`

**Best Cross-Validation R² Score:** 0.7103

## Final Model Selection

The Controlled Decision Tree Regressor was selected as the final model because it achieved the lowest testing RMSE (0.6390) and highest testing R² (0.6884) among the evaluated models.

The optimized Decision Tree achieved almost identical performance, but did not improve the test-set metrics.

## Project Structure

```text
AI_ML_Internship_Task_3/
│
├── model/
│   └── final_decision_tree_model.pkl
│
├── results/
│   ├── model_comparison.csv
│   ├── cross_validation_results.csv
│   └── grid_search_results.csv
│
├── AI_ML_Task3_Model_Validation_Tuning.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone <your-github-repository-url>
```

### 2. Navigate to the project directory

```bash
cd AI_ML_Internship_Task_3
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install the required libraries

```bash
pip install -r requirements.txt
```

### 6. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open `AI_ML_Task3_Model_Validation_Tuning.ipynb` and execute the notebook cells.

The California Housing dataset is fetched through Scikit-learn and may require an internet connection on the first download.

## Loading the Saved Model

The trained model can be loaded using Joblib:

```python
import joblib

model = joblib.load("model/final_decision_tree_model.pkl")
```

Make predictions using input data with the same eight features and feature order used during training:

```python
predictions = model.predict(sample_data)
print(predictions)
```

## Conclusion

This project demonstrates the importance of model validation, overfitting control, cross-validation, and hyperparameter tuning in machine learning.

The experiments showed that an unrestricted Decision Tree can memorize training data, while controlling its complexity improves performance on unseen data.

The project also demonstrated how GridSearchCV can systematically search for suitable hyperparameters and how model performance can be compared using RMSE and R² scores.