"""
Electric Vehicle Population Data — Full ML Project
=================================================
Goal : Predict Electric Range with complete ML pipeline
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# LOAD & CLEAN DATA
# ============================================================
def load_and_clean(file_path):

    print("\nLoading data...")
    df = pd.read_csv(file_path, low_memory=False)

    df.columns = df.columns.str.strip()
    df = df.drop_duplicates().dropna(how='all')

    # Convert numeric safely
    for col in ['Electric Range', 'Model Year', 'Base MSRP']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Cleaning rules
    if 'Model Year' in df.columns:
        df = df[df['Model Year'] >= 2000]

    if 'Electric Range' in df.columns:
        df = df[df['Electric Range'] > 10]
        df['Electric Range'].fillna(df['Electric Range'].median(), inplace=True)

    if 'Base MSRP' in df.columns:
        df['Base MSRP'].fillna(df['Base MSRP'].median(), inplace=True)

    # Fill categorical safely
    for col in ['Make', 'Electric Vehicle Type', 'CAFV Eligibility']:
        if col in df.columns:
            df[col].fillna("Unknown", inplace=True)

    return df


# ============================================================
# FEATURE SELECTION
# ============================================================
def get_features(df):

    target = 'Electric Range'

    numeric_features = [col for col in ['Model Year', 'Base MSRP'] if col in df.columns]
    categorical_features = [col for col in ['Make', 'Electric Vehicle Type', 'CAFV Eligibility'] if col in df.columns]

    features = numeric_features + categorical_features

    X = df[features]
    y = df[target]

    return X, y, numeric_features, categorical_features


# ============================================================
# BUILD PIPELINE
# ============================================================
def build_pipeline(numeric_features, categorical_features):

    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown='ignore')

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )

    model = RandomForestRegressor(random_state=42)

    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', model)
    ])

    return pipeline


# ============================================================
# TRAIN WITH GRID SEARCH
# ============================================================
def train_model(pipeline, X, y):

    print("\nTraining model with Grid Search...")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    param_grid = {
        'model__n_estimators': [100, 150],
        'model__max_depth': [10, None],
        'model__min_samples_split': [2, 5]
    }

    grid = GridSearchCV(
        pipeline,
        param_grid,
        cv=3,
        scoring='r2',
        n_jobs=-1
    )

    grid.fit(X_train, y_train)

    print("\nBest Parameters Found:")
    print(grid.best_params_)

    best_model = grid.best_estimator_

    predictions = best_model.predict(X_test)

    # metrics
    mean_absolute_error_value = mean_absolute_error(y_test, predictions)
    mean_squared_error_value = mean_squared_error(y_test, predictions)
    root_mean_squared_error_value = np.sqrt(mean_squared_error_value)
    r2_score_value = r2_score(y_test, predictions)

    print("\nMODEL PERFORMANCE")
    print("="*60)
    print("Mean Absolute Error :", round(mean_absolute_error_value, 2))
    print("Mean Squared Error :", round(mean_squared_error_value, 2))
    print("Root Mean Squared Error :", round(root_mean_squared_error_value, 2))
    print("R2 Score :", round(r2_score_value, 4))

    # Cross Validation
    cv_scores = cross_val_score(best_model, X, y, cv=5, scoring='r2')
    print("Cross Validated R2 Score :", round(cv_scores.mean(), 4))

    return best_model, X_test, y_test, predictions


# ============================================================
# VISUALIZATION
# ============================================================
def graphs(actual, predicted):

    # Actual vs Predicted
    plt.figure(figsize=(8,6))
    plt.scatter(actual, predicted)
    plt.plot([actual.min(), actual.max()], [actual.min(), actual.max()], 'red')
    plt.title("Actual vs Predicted Values")
    plt.grid(True)
    plt.show()

    # Residual Plot
    residuals = actual - predicted
    plt.figure(figsize=(8,6))
    plt.scatter(predicted, residuals)
    plt.axhline(0)
    plt.title("Residual Plot")
    plt.grid(True)
    plt.show()

    # Error Distribution
    plt.figure(figsize=(8,6))
    plt.hist(residuals, bins=30)
    plt.title("Error Distribution")
    plt.grid(True)
    plt.show()


# ============================================================
# OUTPUT PREDICTIONS
# ============================================================
def make_predictions(model, X_test, y_test):

    print("\nSample Predictions")
    print("="*60)

    results = X_test.copy()
    results['Actual Value'] = y_test.values
    results['Predicted Value'] = model.predict(X_test)

    print(results.head(10))

    results.to_csv("predictions_output.csv", index=False)
    print("\nPredictions saved to 'predictions_output.csv'")


# ============================================================
# USER INPUT PREDICTION
# ============================================================
def predict_new(model):

    print("\nEnter details for prediction")

    try:
        year = int(input("Enter Model Year: "))
    except:
        year = 2020

    make = input("Enter Make: ")
    ev_type = input("Enter Electric Vehicle Type: ")
    cafv = input("Enter CAFV Eligibility: ")

    new_data = pd.DataFrame([{
        'Model Year': year,
        'Make': make,
        'Electric Vehicle Type': ev_type,
        'CAFV Eligibility': cafv
    }])

    prediction = model.predict(new_data)

    print("\nPredicted Electric Range:", round(prediction[0], 2))


# ============================================================
# MAIN
# ============================================================
def main():

    file_path = '/Users/shashank/Downloads/Electric_Vehicle_Population_Data.csv'

    df = load_and_clean(file_path)

    if 'Electric Range' not in df.columns:
        print("Target column missing")
        return

    X, y, numeric_features, categorical_features = get_features(df)

    pipeline = build_pipeline(numeric_features, categorical_features)

    model, X_test, y_test, predictions = train_model(pipeline, X, y)

    graphs(y_test, predictions)

    make_predictions(model, X_test, y_test)

    predict_new(model)

    print("\n" + "="*60)
    print("FULL MACHINE LEARNING PROJECT COMPLETED")
    print("="*60)


# ============================================================
# RUN
# ============================================================
if __name__ == "__main__":
    main()
