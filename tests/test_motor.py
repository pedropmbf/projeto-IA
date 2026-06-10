"""Testes do motor fuzzy e do sistema de credito."""
import numpy as np

from src.sistema_credito import (COLUNAS_ENTRADA, criar_sistema_credito, decidir)


def test_saida_no_intervalo():
    sis = criar_sistema_credito()
    r = sis.inferir({"comprometimento": 50, "score": 50, "estabilidade": 8, "valor_garantia": 75})
    assert 0.0 <= r <= 100.0


def test_ordenacao_risco():
    sis = criar_sistema_credito()
    bom = {"comprometimento": 35, "score": 90, "estabilidade": 15, "valor_garantia": 30}
    ruim = {"comprometimento": 85, "score": 15, "estabilidade": 1, "valor_garantia": 135}
    assert sis.inferir(bom) < sis.inferir(ruim)


def test_lote_igual_individual():
    sis = criar_sistema_credito()
    perfis = [
        {"comprometimento": 20, "score": 80, "estabilidade": 10, "valor_garantia": 40},
        {"comprometimento": 70, "score": 30, "estabilidade": 2, "valor_garantia": 120},
    ]
    X = np.array([[p[c] for c in COLUNAS_ENTRADA] for p in perfis])
    lote = sis.inferir_lote(X)
    individual = np.array([sis.inferir(p) for p in perfis])
    assert np.allclose(lote, individual, atol=1e-9)


def test_decisao_faixas():
    assert decidir(10) == "APROVAR"
    assert decidir(50) == "REVISAR"
    assert decidir(90) == "NEGAR"


def test_numero_minimo_regras():
    # lauda Parte 1: pelo menos 12 regras
    assert len(criar_sistema_credito().regras) >= 12


def test_clip_entrada_fora_universo():
    sis = criar_sistema_credito()
    # valores absurdos devem ser limitados ao universo, sem erro
    r = sis.inferir({"comprometimento": 999, "score": -50, "estabilidade": 100, "valor_garantia": 9999})
    assert 0.0 <= r <= 100.0


def test_explicacao():
    sis = criar_sistema_credito()
    exp = sis.inferir({"comprometimento": 50, "score": 50, "estabilidade": 8, "valor_garantia": 75},
                      explicar=True)
    assert {"saida", "ativacoes", "agregado", "grade_saida"} <= set(exp.keys())
