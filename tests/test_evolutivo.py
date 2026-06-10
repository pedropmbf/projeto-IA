"""Testes da codificacao, aptidao e dos algoritmos AG/PSO."""
import numpy as np

from src.evolutivo.aptidao import FuncaoAptidao
from src.evolutivo.ag import algoritmo_genetico
from src.evolutivo.codificacao import (DIM, construir_sistema, decodificar,
                                       limites, vetor_expert)
from src.evolutivo.pso import pso
from src.sistema_credito import ESPEC_ENTRADAS


def _dados_falsos(n=120, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.random((n, 4)) * np.array([100, 100, 20, 150])
    y = (rng.random(n) < 0.4).astype(int)
    return X, y


def test_dimensao():
    lo, hi = limites()
    assert len(lo) == DIM and len(hi) == DIM


def test_expert_roundtrip():
    picos, pesos = decodificar(vetor_expert())
    assert all(abs(p - 1.0) < 1e-9 for p in pesos)
    assert np.allclose(picos["comprometimento"],
                       ESPEC_ENTRADAS["comprometimento"]["picos"], atol=0.5)


def test_decodificacao_sempre_valida():
    rng = np.random.default_rng(1)
    for _ in range(50):
        picos, _ = decodificar(rng.random(DIM))
        for p0, p1, p2 in picos.values():
            assert p0 < p1 < p2  # particao valida garantida pelo reparo


def test_aptidao_no_intervalo():
    X, y = _dados_falsos()
    apt = FuncaoAptidao(X, y)
    v = apt(vetor_expert())
    assert 0.0 <= v <= 1.0
    assert apt.n_avaliacoes == 1


def test_ag_reprodutivel():
    X, y = _dados_falsos()
    r1 = algoritmo_genetico(FuncaoAptidao(X, y), tamanho_pop=8, n_geracoes=5, seed=7)
    r2 = algoritmo_genetico(FuncaoAptidao(X, y), tamanho_pop=8, n_geracoes=5, seed=7)
    assert abs(r1["melhor_aptidao"] - r2["melhor_aptidao"]) < 1e-12


def test_pso_reprodutivel():
    X, y = _dados_falsos()
    r1 = pso(FuncaoAptidao(X, y), n_particulas=8, n_iteracoes=5, seed=3)
    r2 = pso(FuncaoAptidao(X, y), n_particulas=8, n_iteracoes=5, seed=3)
    assert abs(r1["melhor_aptidao"] - r2["melhor_aptidao"]) < 1e-12


def test_otimizacao_nao_piora_expert():
    # com warm start + elitismo, AG nunca termina abaixo do expert (aptidao de treino)
    X, y = _dados_falsos(seed=5)
    apt = FuncaoAptidao(X, y)
    base = apt(vetor_expert())
    r = algoritmo_genetico(apt, tamanho_pop=10, n_geracoes=8, seed=1)
    assert r["melhor_aptidao"] >= base - 1e-9
    # o melhor genoma constroi um sistema fuzzy valido
    sis = construir_sistema(r["melhor_genoma"])
    assert len(sis.regras) >= 12
