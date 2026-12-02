"""Fixtures : préparées une seule fois, partagées par tous les tests."""
import pytest
from src.data import load_data, split
from src.model import build_model
@pytest.fixture(scope="session")
def data():
    """Le jeu complet : X, y."""
    return load_data()
@pytest.fixture(scope="session")
def splits(data):
    """Le découpage : X_tr, X_te, y_tr, y_te."""
    X, y = data
    return split(X, y)
@pytest.fixture(scope="session")
def model(splits):
    """Le modèle entraîné sur le jeu d'entraînement."""
    X_tr, X_te, y_tr, y_te = splits
    return build_model().fit(X_tr, y_tr)