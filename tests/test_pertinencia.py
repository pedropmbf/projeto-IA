"""Testes das funcoes de pertinencia."""
import numpy as np

from src.fuzzy import pertinencia as P


def test_triangular_pico():
    assert P.triangular(5, 0, 5, 10) == 1.0


def test_triangular_zero_fora():
    assert P.triangular(-1, 0, 5, 10) == 0.0
    assert P.triangular(11, 0, 5, 10) == 0.0


def test_triangular_meio():
    assert abs(float(P.triangular(2.5, 0, 5, 10)) - 0.5) < 1e-9


def test_triangular_ombro_esquerda():
    # a == b: grau 1 no pico (esquerda) e descendo ate c
    assert P.triangular(0, 0, 0, 10) == 1.0
    assert abs(float(P.triangular(5, 0, 0, 10)) - 0.5) < 1e-9


def test_triangular_vetorizado():
    x = np.array([0.0, 5.0, 10.0])
    assert np.allclose(P.triangular(x, 0, 5, 10), [0.0, 1.0, 0.0])


def test_trapezoidal_plato():
    assert P.trapezoidal(5, 0, 3, 7, 10) == 1.0
    assert abs(float(P.trapezoidal(1.5, 0, 3, 7, 10)) - 0.5) < 1e-9


def test_gaussiana_pico():
    assert abs(float(P.gaussiana(3, 3, 1)) - 1.0) < 1e-9
    assert P.gaussiana(100, 3, 1) < 1e-6


def test_intervalo_valido():
    x = np.linspace(-5, 15, 100)
    for r in (P.triangular(x, 0, 5, 10),
              P.trapezoidal(x, 0, 3, 7, 10),
              P.gaussiana(x, 5, 2)):
        assert r.min() >= 0.0 and r.max() <= 1.0
