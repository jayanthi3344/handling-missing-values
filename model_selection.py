import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Step 2: Load the dataset
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

print("Dataset shape:", X.shape)
print("\nFirst 5 rows:")
print(X.head())
print(y.value_counts())

# Step 3: Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# Step 4: Create the classification algorithms
models = {
    "Logistic Regression": LogisticRegression(max_iter=5000),
    "KNN": KNeighborsClassifier(),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "SVM": SVC(),
}

# Step 5: Define hyperparameters (Pipeline uses double-underscore syntax)
param_grids = {
    "Logistic Regression": {
        "model__C": [0.1, 1, 10],
        "model__solver": ["liblinear"],
    },
    "KNN": {
        "model__n_neighbors": [3, 5, 7, 9],
        "model__weights": ["uniform", "distance"],
    },
    "Decision Tree": {
        "model__max_depth": [None, 3, 5, 10],
        "model__min_samples_split": [2, 5, 10],
    },
    "Random Forest": {
        "model__n_estimators": [100, 200],
        "model__max_depth": [None, 5, 10],
    },
    "SVM": {
        "model__C": [0.1, 1, 10],
        "model__kernel": ["linear", "rbf"],
        "model__gamma": ["scale", "auto"],
    },
}

# Step 6 & 7: Run GridSearchCV with K-fold cross-validation for every algorithm
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = []
best_models = {}

for model_name, model in models.items():
    print("\n" + "=" * 60)
    print("Running:", model_name)
    print("=" * 60)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", model),
    ])

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grids[model_name],
        scoring="f1",
        cv=cv,
        n_jobs=-1,
    )
    grid_search.fit(X_train, y_train)

    best_models[model_name] = grid_search.best_estimator_
    results.append({
        "Model": model_name,
        "Best F1 Score": grid_search.best_score_,
        "Best Parameters": grid_search.best_params_,
    })

    print("Best F1 Score:", round(grid_search.best_score_, 4))
    print("Best Parameters:", grid_search.best_params_)

# Step 8: Display all model results
results_df = pd.DataFrame(results).sort_values(by="Best F1 Score", ascending=False)
results_df = results_df.reset_index(drop=True)

print("\n" + "=" * 60)
print("Model Comparison")
print("=" * 60)
print(results_df[["Model", "Best F1 Score"]].to_string(index=False))

# Step 9: Select the highest F1 model, evaluate on test set, and serialize
best_model_name = results_df.loc[0, "Model"]
best_model = best_models[best_model_name]
best_cv_f1 = results_df.loc[0, "Best F1 Score"]

print("\nBest model based on CV F1-score:")
print(best_model_name)
print("\nBest CV F1-score:")
print(round(best_cv_f1, 4))

y_pred = best_model.predict(X_test)
print("\nTest Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Test F1-score:", round(f1_score(y_test, y_pred), 4))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

joblib.dump(best_model, "best_model.joblib")


