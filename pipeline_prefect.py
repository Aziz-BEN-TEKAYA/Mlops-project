"""Pipeline Prefect : automatisation des étapes du projet (atelier 3).

Usage :
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow train
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow api      (API FastAPI, port 8000)
    python pipeline_prefect.py --flow mlflow   (interface MLflow, port 5000)
"""

import argparse
import subprocess  # nosec B404 : commandes fixes, sans shell
import sys
from pathlib import Path

from prefect import flow, get_run_logger, task

# Python de l'environnement actif (le venv quand il est activé)
PYTHON = sys.executable
# Dossier du projet : les commandes y sont toujours exécutées, même quand
# le flow est lancé par le worker de deploiement_prefect.py
PROJECT_DIR = Path(__file__).resolve().parent
MAIN_PY = "main.py"
MODEL_PATH = PROJECT_DIR / "model.joblib"
# Les outils de qualité ne scannent QUE ces fichiers (pas le venv)
CODE_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py", "app.py"]


def run_command(command):
    """Exécute une commande, affiche sa sortie et échoue si elle échoue."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(command))
    result = subprocess.run(  # nosec B603 : pas de shell, arguments fixes
        command,
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.stdout:
        logger.info(result.stdout)
    if result.returncode != 0:
        logger.error(result.stderr)
        raise RuntimeError(f"Échec de la commande : {' '.join(command)}")


# ---------------------------------------------------------------- tasks ----


@task(name="install-dependencies")
def install_dependencies():
    """Installe les dépendances listées dans requirements.txt."""
    run_command([PYTHON, "-m", "pip", "install", "-q", "-r", "requirements.txt"])


@task(name="format-code")
def format_code():
    """Formate le code avec black."""
    run_command([PYTHON, "-m", "black", *CODE_FILES])


@task(name="check-quality")
def check_quality():
    """Vérifie la qualité du code avec flake8."""
    run_command(
        [
            PYTHON,
            "-m",
            "flake8",
            "--max-line-length=100",
            "--extend-ignore=E203",
            *CODE_FILES,
        ]
    )


@task(name="check-security")
def check_security():
    """Analyse la sécurité du code avec bandit (sévérité moyenne et plus)."""
    run_command([PYTHON, "-m", "bandit", "-ll", "-q", *CODE_FILES])


@task(name="run-tests")
def run_tests():
    """Exécute les tests unitaires avec pytest."""
    run_command([PYTHON, "-m", "pytest", "-q", "tests/"])


@task(name="prepare-data")
def prepare_data():
    """Prépare les données (main.py --prepare)."""
    run_command([PYTHON, MAIN_PY, "--prepare"])


@task(name="train-model")
def train_model():
    """Entraîne le modèle (main.py --train)."""
    run_command([PYTHON, MAIN_PY, "--train"])


@task(name="save-model")
def save_model():
    """Vérifie que le modèle a bien été sauvegardé dans model.joblib."""
    logger = get_run_logger()
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} introuvable : l'entraînement a échoué")
    taille = MODEL_PATH.stat().st_size / 1e6
    logger.info("Modèle sauvegardé : %s (%.1f Mo)", MODEL_PATH, taille)


@task(name="load-model")
def load_model():
    """Charge le modèle sauvegardé (main.py --load)."""
    run_command([PYTHON, MAIN_PY, "--load"])


@task(name="evaluate-model")
def evaluate_model():
    """Évalue le modèle sur le jeu de test (main.py --evaluate)."""
    run_command([PYTHON, MAIN_PY, "--evaluate"])


@task(name="predict")
def predict():
    """Prédit le niveau d'études sur quelques exemples (main.py --predict)."""
    run_command([PYTHON, MAIN_PY, "--predict"])


@task(name="run-api")
def run_api():
    """Lance l'API FastAPI avec uvicorn (reste active jusqu'à Ctrl+C)."""
    logger = get_run_logger()
    logger.info("API sur http://127.0.0.1:8000/docs (Ctrl+C pour arrêter)")
    # Sortie non capturée : les logs d'uvicorn s'affichent en direct
    subprocess.run(  # nosec B603
        [
            PYTHON,
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
        ],  # nosec B104
        cwd=PROJECT_DIR,
        check=True,
    )


@task(name="run-mlflow-ui")
def run_mlflow_ui():
    """Lance l'interface MLflow (reste active jusqu'à Ctrl+C)."""
    logger = get_run_logger()
    logger.info("Interface MLflow sur http://127.0.0.1:5000 (Ctrl+C pour arrêter)")
    subprocess.run(  # nosec B603
        [
            PYTHON,
            "-m",
            "mlflow",
            "ui",
            "--backend-store-uri",
            "sqlite:///mlflow.db",
            "--host",
            "0.0.0.0",  # nosec B104
            "--port",
            "5000",
        ],
        cwd=PROJECT_DIR,
        check=True,
    )


# ---------------------------------------------------------------- flows ----


@flow(name="install", log_prints=True)
def flow_install():
    install_dependencies()


@flow(name="code", log_prints=True)
def flow_code():
    format_code()
    check_quality()
    check_security()
    run_tests()


@flow(name="train", log_prints=True)
def flow_train():
    prepare_data()
    train_model()


@flow(name="evaluate", log_prints=True)
def flow_evaluate():
    load_model()
    evaluate_model()


@flow(name="predict", log_prints=True)
def flow_predict():
    load_model()
    predict()


@flow(name="api", log_prints=True)
def flow_api():
    run_api()


@flow(name="mlflow", log_prints=True)
def flow_mlflow():
    run_mlflow_ui()


@flow(name="all", log_prints=True)
def flow_all():
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_tests()
    prepare_data()
    train_model()
    save_model()
    evaluate_model()
    predict()


FLOWS = {
    "install": flow_install,
    "code": flow_code,
    "train": flow_train,
    "evaluate": flow_evaluate,
    "predict": flow_predict,
    "all": flow_all,
    "api": flow_api,
    "mlflow": flow_mlflow,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect du projet")
    parser.add_argument(
        "--flow", choices=FLOWS.keys(), required=True, help="flow à lancer"
    )
    args = parser.parse_args()
    FLOWS[args.flow]()
