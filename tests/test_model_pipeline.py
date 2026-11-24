"""Tests unitaires de model_pipeline.py."""

from model_pipeline import prepare_data


def test_prepare_data_shapes():
    """Après suppression des doublons : 32 537 lignes, découpées 80 / 20."""
    X_train, X_test, y_train, y_test = prepare_data("adult.data")
    assert len(X_train) + len(X_test) == 32537
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)


def test_target_has_four_levels():
    """La cible ne contient que les niveaux 1 à 4."""
    _, _, y_train, y_test = prepare_data("adult.data")
    assert set(y_train.unique()) == {1, 2, 3, 4}
    assert set(y_test.unique()) <= {1, 2, 3, 4}


def test_no_data_leakage():
    """Les colonnes qui définissent la cible ne sont pas dans X."""
    X_train, _, _, _ = prepare_data("adult.data")
    assert "education" not in X_train.columns
    assert "education_num" not in X_train.columns


def test_no_missing_values():
    """Le nettoyage ne laisse aucune valeur manquante."""
    X_train, X_test, _, _ = prepare_data("adult.data")
    assert X_train.isna().sum().sum() == 0
    assert X_test.isna().sum().sum() == 0
