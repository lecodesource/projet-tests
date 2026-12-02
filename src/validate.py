"""Vérifie les données avant de les donner au modèle."""
from sklearn.datasets import load_breast_cancer
COLONNES = list(load_breast_cancer().feature_names)

def validate_input(X):
    """Lève ValueError si X n'est pas utilisable par le modèle."""
    manquantes = sorted(set(COLONNES) - set(X.columns))
    if manquantes:
        raise ValueError(f"colonnes manquantes : {manquantes}")
    if X[COLONNES].isna().any().any():
        raise ValueError("valeurs manquantes")
    if (X[COLONNES] < 0).any().any():
        raise ValueError("valeurs négatives")