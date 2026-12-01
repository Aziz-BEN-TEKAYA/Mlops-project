import tempfile
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income",
]

NUMERIC_FEATURES = ["age", "hours_per_week", "gain"]
CATEGORICAL_FEATURES = [
    "workclass",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "region",
    "income",
]
TARGET = "education_level"

# ----- Configuration MLflow (atelier 5) -----
PROJECT_DIR = Path(__file__).resolve().parent
# Même base SQLite que l'interface : mlflow ui --backend-store-uri sqlite:///mlflow.db
MLFLOW_TRACKING_URI = f"sqlite:///{(PROJECT_DIR / 'mlflow.db').as_posix()}"
MLFLOW_EXPERIMENT = "adult-education-level"
# Nom du modèle dans le Model Registry : chaque entraînement = une nouvelle version
REGISTERED_MODEL_NAME = "education-level-classifier"

# Hyperparamètres du modèle (enregistrés dans MLflow à chaque entraînement)
MODEL_PARAMS = {
    "n_estimators": 300,
    "max_depth": 18,
    "min_samples_leaf": 3,
    "class_weight": "balanced",
}

REGION_MAP = {
    # Amérique du Nord
    "United-States": "North-America",
    "Canada": "North-America",
    "Outlying-US(Guam-USVI-etc)": "North-America",
    # Amérique centrale / Caraïbes
    "Mexico": "Central-America",
    "Puerto-Rico": "Central-America",
    "Cuba": "Central-America",
    "Honduras": "Central-America",
    "Jamaica": "Central-America",
    "Guatemala": "Central-America",
    "Nicaragua": "Central-America",
    "El-Salvador": "Central-America",
    "Haiti": "Central-America",
    "Dominican-Republic": "Central-America",
    "Trinadad&Tobago": "Central-America",
    # Amérique du Sud
    "Columbia": "South-America",
    "Ecuador": "South-America",
    "Peru": "South-America",
    # Europe
    "England": "Europe",
    "Germany": "Europe",
    "Italy": "Europe",
    "Poland": "Europe",
    "Portugal": "Europe",
    "France": "Europe",
    "Greece": "Europe",
    "Ireland": "Europe",
    "Scotland": "Europe",
    "Hungary": "Europe",
    "Holand-Netherlands": "Europe",
    "Yugoslavia": "Europe",
    # Asie ('South' = Corée du Sud dans ce dataset)
    "India": "Asia",
    "China": "Asia",
    "Japan": "Asia",
    "Philippines": "Asia",
    "Vietnam": "Asia",
    "Taiwan": "Asia",
    "Iran": "Asia",
    "Thailand": "Asia",
    "Cambodia": "Asia",
    "Laos": "Asia",
    "Hong": "Asia",
    "South": "Asia",
    # Afrique
    "South-Africa": "Africa",
}


def prepare_data(file_path="adult.data", test_size=0.2, random_state=42):

    df = pd.read_csv(
        file_path, header=None, names=COLUMNS, na_values="?", skipinitialspace=True
    )

    df = df.drop_duplicates().copy()

    df["native_country"] = df["native_country"].fillna("United-States")

    never_worked = (df["workclass"] == "Never-worked") & df["occupation"].isna()
    df.loc[never_worked, "occupation"] = "None"
    df["workclass"] = df["workclass"].fillna("Unknown")
    df["occupation"] = df["occupation"].fillna("Unknown")

    df["gain"] = df["capital_gain"] - df["capital_loss"]
    df["region"] = df["native_country"].map(REGION_MAP)

    df[TARGET] = pd.cut(
        df["education_num"], bins=[0, 3, 8, 12, 16], labels=[1, 2, 3, 4]
    ).astype(int)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )


def train_model(X_train, y_train, params=None, random_state=42):

    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    classifier = RandomForestClassifier(
        **(params or MODEL_PARAMS), n_jobs=-1, random_state=random_state
    )
    model = Pipeline([("preprocess", preprocessor), ("model", classifier)])
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):

    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "balanced_accuracy": round(balanced_accuracy_score(y_test, y_pred), 4),
        "f1_macro": round(f1_score(y_test, y_pred, average="macro"), 4),
        "f1_weighted": round(f1_score(y_test, y_pred, average="weighted"), 4),
    }
    print(classification_report(y_test, y_pred, digits=3))
    print("Matrice de confusion (lignes = vrai niveau, colonnes = prédit) :")
    print(confusion_matrix(y_test, y_pred))
    return metrics


def save_model(model, file_path="model.joblib"):

    joblib.dump(model, file_path)


def load_model(file_path="model.joblib"):

    return joblib.load(file_path)


def predict(model, X):
    """Prédit le niveau d'études (1 à 4) pour chaque ligne de X."""
    return model.predict(X)


def setup_mlflow(experiment_name=MLFLOW_EXPERIMENT):
    """Configure MLflow : base SQLite du projet et nom de l'expérience."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(experiment_name)


def log_to_mlflow(model, params, metrics, X_test, y_test):
    """Enregistre dans le run MLflow actif : paramètres, métriques, artefacts, modèle."""
    # Hyperparamètres
    for name, value in params.items():
        mlflow.log_param(name, value)
    # Métriques
    for name, value in metrics.items():
        mlflow.log_metric(name, value)
    # Artefacts : rapport de classification et matrice de confusion
    y_pred = model.predict(X_test)
    with tempfile.TemporaryDirectory() as tmp:
        report_path = Path(tmp) / "classification_report.txt"
        report_path.write_text(
            classification_report(y_test, y_pred, digits=3), encoding="utf-8"
        )
        mlflow.log_artifact(str(report_path))
        cm_path = Path(tmp) / "confusion_matrix.csv"
        labels = sorted(y_test.unique())
        pd.DataFrame(
            confusion_matrix(y_test, y_pred, labels=labels),
            index=[f"vrai_{n}" for n in labels],
            columns=[f"predit_{n}" for n in labels],
        ).to_csv(cm_path)
        mlflow.log_artifact(str(cm_path))
    # Modèle (avec un exemple d'entrée pour la signature)
    # cloudpickle : format compatible avec toutes les versions de MLflow
    # (le format par défaut "skops" refuse les arbres de décision sans
    # configuration supplémentaire)
    # registered_model_name : inscrit le modèle dans le Model Registry,
    # ce qui crée automatiquement une nouvelle version (v1, v2, v3...)
    model_info = mlflow.sklearn.log_model(
        model,
        name="model",
        input_example=X_test.head(3),
        serialization_format="cloudpickle",
        registered_model_name=REGISTERED_MODEL_NAME,
    )
    # Description de la version : hyperparamètres et score, visibles dans l'onglet Models
    version = model_info.registered_model_version
    mlflow.MlflowClient().update_model_version(
        name=REGISTERED_MODEL_NAME,
        version=version,
        description=(
            f"Random Forest - n_estimators={params['n_estimators']}, "
            f"max_depth={params['max_depth']} | "
            f"f1_macro={metrics['f1_macro']}, accuracy={metrics['accuracy']}"
        ),
    )
    return version
