"""Baselines para comparacao (exigencia das duas laudas).

  - busca_aleatoria         : amostra cromossomos ao acaso (mesmo orcamento do AG/PSO).
  - baseline_expert         : sistema fuzzy SEM otimizacao (parametros do especialista).
  - baseline_regressao_log. : metodo alternativo simples (Regressao Logistica, via sklearn).
"""
import numpy as np

from src.evolutivo.codificacao import DIM, vetor_expert


def busca_aleatoria(aptidao, n_avaliacoes=930, seed=0):
    rng = np.random.default_rng(seed)
    melhor, melhor_fit, hist = None, -np.inf, []
    for _ in range(n_avaliacoes):
        ind = rng.random(DIM)
        f = aptidao(ind)
        if f > melhor_fit:
            melhor_fit, melhor = f, ind
        hist.append(melhor_fit)
    return {
        "algoritmo": "BuscaAleatoria",
        "melhor_genoma": melhor,
        "melhor_aptidao": float(melhor_fit),
        "historico_melhor": hist,
        "seed": seed,
    }


def baseline_expert(aptidao):
    g = vetor_expert()
    return {
        "algoritmo": "FuzzyExpert",
        "melhor_genoma": g,
        "melhor_aptidao": float(aptidao(g)),
    }


def baseline_regressao_logistica(X_tr, y_tr, X_te):
    """Retorna os scores (prob. de inadimplencia) da regressao logistica no teste."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    escala = StandardScaler().fit(X_tr)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(escala.transform(X_tr), y_tr)
    return clf.predict_proba(escala.transform(X_te))[:, 1]
