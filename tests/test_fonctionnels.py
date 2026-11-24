"""Tests fonctionnels : on lance main.py comme un utilisateur et on vérifie le résultat.

Contrairement aux tests unitaires (qui appellent une fonction), ces tests
exécutent les vraies commandes en ligne de commande, de bout en bout.
Le modèle est entraîné une seule fois dans un dossier temporaire, pour ne
pas écraser le model.joblib du projet.
"""

import ast
import os
import subprocess  # nosec B404 : commandes fixes, sans shell
import sys
from pathlib import Path

import pytest

PROJECT_DIR = Path(__file__).resolve().parent.parent
F1_MACRO_MINIMUM = 0.45  # seuil de qualité : en dessous, le modèle est refusé


def run_main(*options):
    """Lance `python main.py <options>` depuis le dossier du projet."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    return subprocess.run(  # nosec B603 : pas de shell, arguments fixes
        [sys.executable, "main.py", *options],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )


@pytest.fixture(scope="module")
def trained_model(tmp_path_factory):
    """Entraîne le modèle une fois (main.py --train) et renvoie son chemin."""
    model_path = tmp_path_factory.mktemp("modele") / "model.joblib"
    result = run_main("--train", "--model", str(model_path))
    assert result.returncode == 0, result.stderr
    return model_path


def test_sans_option_affiche_aide():
    """Sans option, main.py affiche l'aide au lieu de planter."""
    result = run_main()
    assert result.returncode == 0
    assert "usage" in result.stdout


def test_prepare_affiche_les_donnees():
    """--prepare affiche la taille du train et du test."""
    result = run_main("--prepare")
    assert result.returncode == 0, result.stderr
    assert "Train : (26029, 11)" in result.stdout
    assert "Test : (6508, 11)" in result.stdout


def test_train_cree_le_modele(trained_model):
    """--train produit un fichier modèle non vide."""
    assert trained_model.exists()
    assert trained_model.stat().st_size > 0


def test_load_recharge_le_modele(trained_model):
    """--load recharge le modèle sauvegardé."""
    result = run_main("--load", "--model", str(trained_model))
    assert result.returncode == 0, result.stderr
    assert "Modèle chargé" in result.stdout


def test_evaluate_respecte_le_seuil_de_qualite(trained_model):
    """--evaluate donne un F1 macro au moins égal au seuil de qualité."""
    result = run_main("--evaluate", "--model", str(trained_model))
    assert result.returncode == 0, result.stderr
    ligne = next(ln for ln in result.stdout.splitlines() if ln.startswith("Métriques :"))
    metrics = ast.literal_eval(ligne.split(":", 1)[1].strip())
    assert metrics["f1_macro"] >= F1_MACRO_MINIMUM
    assert 0 <= metrics["accuracy"] <= 1


def test_predict_donne_des_niveaux_valides(trained_model):
    """--predict affiche 5 prédictions, toutes entre 1 et 4."""
    result = run_main("--predict", "--model", str(trained_model))
    assert result.returncode == 0, result.stderr
    lignes = [ln for ln in result.stdout.splitlines() if ln.startswith("Niveau prédit")]
    assert len(lignes) == 5
    niveaux = [int(ln.split(":")[1].split("|")[0]) for ln in lignes]
    assert all(niveau in {1, 2, 3, 4} for niveau in niveaux)


def test_evaluate_sans_modele_echoue_proprement(tmp_path):
    """Sans fichier modèle, --evaluate échoue (code de sortie non nul)."""
    result = run_main("--evaluate", "--model", str(tmp_path / "absent.joblib"))
    assert result.returncode != 0
