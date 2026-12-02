"""Tests des données et du découpage."""
import pytest
from src.data import split
def test_dimensions(data):
    X, y = data
    assert X.shape == (569, 30)
    assert len(y) == 569
def test_cible_binaire(data):
    X, y = data
    assert set(y.unique()) == {0, 1}
def test_classe_positive_malin(data):
    X, y = data
    n_malins = int(y.sum())
    assert n_malins == 212, "1 doit coder une tumeur maligne (212 cas)"

def test_pas_de_chevauchement(splits):
    X_tr, X_te, y_tr, y_te = splits
    assert set(X_tr.index).isdisjoint(X_te.index)
    assert len(X_tr) + len(X_te) == 569

@pytest.mark.parametrize("seed", range(10))
def test_split_stratifie(data, seed):
    X, y = data
    X_tr, X_te, y_tr, y_te = split(X, y, seed=seed)
    ecart = float(abs(y_te.mean() - y.mean()))
    assert ecart < 0.01, "proportion de malins différente dans le test"    