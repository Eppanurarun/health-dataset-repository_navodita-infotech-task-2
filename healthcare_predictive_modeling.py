import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATASETS = {
    "diabetes": BASE_DIR / "archive (9)" / "diabetes.csv",
    "heart": BASE_DIR / "archive (10)" / "cleanned.csv",
    "readmission": BASE_DIR / "archive (11)" / "diabetic_data.csv",
    "breast_cancer": BASE_DIR / "archive (12)" / "breast-cancer.csv",
}


def load_diabetes_data():
    df = pd.read_csv(DATASETS["diabetes"])
    X = df.drop(columns=["Outcome"])
    y = df["Outcome"].astype(int)
    return X, y


def load_heart_data():
    df = pd.read_csv(DATASETS["heart"])
    if "num" in df.columns:
        df["target"] = (df["num"] > 0).astype(int)
        X = df.drop(columns=["num", "target"])
        y = df["target"]
    else:
        raise ValueError("Expected a 'num' target column in the heart disease dataset.")
    return X, y


def load_readmission_data():
    df = pd.read_csv(DATASETS["readmission"])
    df = df.copy()
    df["readmitted_binary"] = df["readmitted"].map({"NO": 0, ">30": 1, "<30": 1})
    df = df[df["readmitted_binary"].notna()]
    y = df["readmitted_binary"].astype(int)
    X = df.drop(columns=["encounter_id", "patient_nbr", "readmitted", "readmitted_binary"])
    return X, y


def load_breast_cancer_data():
    df = pd.read_csv(DATASETS["breast_cancer"])
    if "id" in df.columns:
        df = df.drop(columns=["id"])
    X = df.drop(columns=["diagnosis"])
    y = df["diagnosis"].map({"M": 1, "B": 0}).astype(int)
    return X, y


def build_preprocessor(X: pd.DataFrame):
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(include=[object, "category", bool]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )
    return preprocessor


def train_and_evaluate(name: str, load_fn):
    print(f"\n=== Dataset: {name} ===")
    X, y = load_fn()
    print(f"Shape: X={X.shape}, y={y.shape}")
    print("Target distribution:\n", y.value_counts(normalize=True))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor(X_train)

    model = Pipeline(
        steps=[("preprocessor", preprocessor), ("classifier", RandomForestClassifier(random_state=42, n_estimators=100))]
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("Accuracy:", model.score(X_test, y_test))
    print("Classification report:\n", classification_report(y_test, y_pred, zero_division=0))
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))

    if len(X) > 20000:
        X_small = X.sample(n=20000, random_state=42)
        y_small = y.loc[X_small.index]
        cv_scores = cross_val_score(model, X_small, y_small, cv=3, scoring="accuracy")
        print("3-fold CV accuracy on 20k sample:", np.round(cv_scores, 3))
    else:
        cv_scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")
        print("5-fold CV accuracy:", np.round(cv_scores, 3))
    print("CV mean accuracy:", np.round(cv_scores.mean(), 3))

    return model


def main():
    models = {}
    loaders = {
        "Diabetes diagnosis": load_diabetes_data,
        "Heart disease classification": load_heart_data,
        "Diabetes patient readmission": load_readmission_data,
        "Breast cancer diagnosis": load_breast_cancer_data,
    }

    for dataset_name, loader in loaders.items():
        try:
            models[dataset_name] = train_and_evaluate(dataset_name, loader)
        except Exception as exc:
            print(f"Failed to train on {dataset_name}: {exc}")

    models_dir = BASE_DIR / "models"
    models_dir.mkdir(exist_ok=True)
    for dataset_name, model in models.items():
        model_file = models_dir / f"{dataset_name.replace(' ', '_').lower()}.joblib"
        try:
            import joblib

            joblib.dump(model, model_file)
            print(f"Saved model: {model_file}")
        except Exception as exc:
            print(f"Could not save model for {dataset_name}: {exc}")


if __name__ == "__main__":
    main()
