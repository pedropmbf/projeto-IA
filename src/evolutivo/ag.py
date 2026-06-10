"""Algoritmo Genetico (AG) com codificacao real.

Operadores:
  - Selecao    : torneio (tam_torneio individuos, vence o de maior aptidao).
  - Cruzamento : BLX-alpha (blend) -- adequado a codificacao real, gera filhos no
                 entorno (e um pouco alem) dos pais.
  - Mutacao    : gaussiana por gene com probabilidade taxa_mutacao, com reflexao
                 nos limites [0,1].
  - Elitismo   : os 'elitismo' melhores passam intactos para a proxima geracao.
Criterio de parada: numero maximo de geracoes.

Maximizacao: a aptidao e a AUC (quanto maior, melhor).
"""
import numpy as np

from src.evolutivo.codificacao import DIM, vetor_expert


def _torneio(pop, fit, k, rng):
    idx = rng.integers(0, len(pop), size=k)
    return pop[idx[np.argmax(fit[idx])]]


def _blx_alpha(p1, p2, alpha, rng):
    lo = np.minimum(p1, p2)
    hi = np.maximum(p1, p2)
    d = hi - lo
    filho = rng.uniform(lo - alpha * d, hi + alpha * d)
    return np.clip(filho, 0.0, 1.0)


def _mutacao(ind, taxa, sigma, rng):
    mask = rng.random(len(ind)) < taxa
    novo = ind.copy()
    novo[mask] += rng.normal(0.0, sigma, int(mask.sum()))
    # reflexao para manter em [0,1]
    novo = np.abs(novo)
    novo = np.where(novo > 1.0, 2.0 - novo, novo)
    return np.clip(novo, 0.0, 1.0)


def algoritmo_genetico(aptidao, tamanho_pop=30, n_geracoes=30, taxa_cruzamento=0.9,
                       taxa_mutacao=0.1, sigma_mutacao=0.10, alpha_blx=0.5,
                       tam_torneio=3, elitismo=2, seed=0, usar_expert=True,
                       verbose=False):
    rng = np.random.default_rng(seed)

    pop = rng.random((tamanho_pop, DIM))
    if usar_expert:
        pop[0] = vetor_expert()
        for i in range(1, min(3, tamanho_pop)):  # alguns vizinhos do expert
            pop[i] = np.clip(vetor_expert() + rng.normal(0, 0.05, DIM), 0, 1)

    fit = np.array([aptidao(ind) for ind in pop])
    hist_melhor, hist_media = [], []

    for gen in range(n_geracoes):
        ordem = np.argsort(-fit)
        pop, fit = pop[ordem], fit[ordem]
        hist_melhor.append(float(fit[0]))
        hist_media.append(float(fit.mean()))
        if verbose:
            print(f"  [AG]  geracao {gen + 1:02d}/{n_geracoes} | "
                  f"melhor AUC={fit[0]:.4f} | media={fit.mean():.4f}")

        nova = [pop[i].copy() for i in range(elitismo)]
        nova_fit = [fit[i] for i in range(elitismo)]  # elites: aptidao conhecida
        while len(nova) < tamanho_pop:
            pai1 = _torneio(pop, fit, tam_torneio, rng)
            pai2 = _torneio(pop, fit, tam_torneio, rng)
            filho = (_blx_alpha(pai1, pai2, alpha_blx, rng)
                     if rng.random() < taxa_cruzamento else pai1.copy())
            filho = _mutacao(filho, taxa_mutacao, sigma_mutacao, rng)
            nova.append(filho)
            nova_fit.append(aptidao(filho))
        pop = np.array(nova[:tamanho_pop])
        fit = np.array(nova_fit[:tamanho_pop])

    ordem = np.argsort(-fit)
    pop, fit = pop[ordem], fit[ordem]
    hist_melhor.append(float(fit[0]))
    hist_media.append(float(fit.mean()))

    return {
        "algoritmo": "AG",
        "melhor_genoma": pop[0].copy(),
        "melhor_aptidao": float(fit[0]),
        "historico_melhor": hist_melhor,
        "historico_media": hist_media,
        "seed": seed,
    }
