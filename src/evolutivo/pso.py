"""Otimizacao por Enxame de Particulas (PSO) continuo.

Cada particula e um cromossomo (vetor em [0,1]^DIM). A particula se move combinando:
  - inercia (w): tendencia de manter a direcao anterior (w decai linearmente);
  - componente cognitiva (c1): atracao para a melhor posicao ja vista pela particula (pbest);
  - componente social (c2): atracao para a melhor posicao do enxame (gbest).

Atualizacao:
  v <- w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x)   (v limitada a +/- v_max)
  x <- clip(x + v, 0, 1)

Mesma funcao de aptidao (AUC) e mesmo orcamento de avaliacoes do AG -> comparacao justa.
"""
import numpy as np

from src.evolutivo.codificacao import DIM, vetor_expert


def pso(aptidao, n_particulas=30, n_iteracoes=30, w_max=0.9, w_min=0.4,
        c1=1.8, c2=1.8, v_max=0.20, seed=0, usar_expert=True, verbose=False):
    rng = np.random.default_rng(seed)

    X = rng.random((n_particulas, DIM))
    if usar_expert:
        X[0] = vetor_expert()
    V = rng.uniform(-v_max, v_max, (n_particulas, DIM))

    fit = np.array([aptidao(x) for x in X])
    pbest, pbest_fit = X.copy(), fit.copy()
    g = int(np.argmax(pbest_fit))
    gbest, gbest_fit = pbest[g].copy(), float(pbest_fit[g])

    hist_melhor = [gbest_fit]
    hist_media = [float(fit.mean())]

    for it in range(n_iteracoes):
        w = w_max - (w_max - w_min) * it / max(1, n_iteracoes - 1)
        r1 = rng.random((n_particulas, DIM))
        r2 = rng.random((n_particulas, DIM))
        V = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest[None, :] - X)
        V = np.clip(V, -v_max, v_max)
        X = np.clip(X + V, 0.0, 1.0)

        fit = np.array([aptidao(x) for x in X])
        melhorou = fit > pbest_fit
        pbest[melhorou] = X[melhorou]
        pbest_fit[melhorou] = fit[melhorou]
        g = int(np.argmax(pbest_fit))
        if pbest_fit[g] > gbest_fit:
            gbest, gbest_fit = pbest[g].copy(), float(pbest_fit[g])

        hist_melhor.append(gbest_fit)
        hist_media.append(float(fit.mean()))
        if verbose:
            print(f"  [PSO] iteracao {it + 1:02d}/{n_iteracoes} | "
                  f"melhor AUC={gbest_fit:.4f} | media={fit.mean():.4f}")

    return {
        "algoritmo": "PSO",
        "melhor_genoma": gbest.copy(),
        "melhor_aptidao": gbest_fit,
        "historico_melhor": hist_melhor,
        "historico_media": hist_media,
        "seed": seed,
    }
