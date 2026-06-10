"""Gerador de dados sinteticos rotulados de risco de credito.

Por que dados sinteticos? Para garantir REPRODUTIBILIDADE total (seed fixa) e
porque conhecemos o "modelo-verdade" que gera a inadimplencia -- o que permite
avaliar objetivamente se o sistema fuzzy (e sua versao otimizada) aprende a
ordenar corretamente o risco. O codigo aceita trocar por um CSV real com as
mesmas colunas sem alterar o restante do projeto.

Modelo-verdade (latente logistico NAO-LINEAR: efeito em U + interacoes):
    z = b0 + 0.0009*(comprometimento - 35)^2        # efeito em U (thin-file + sobre-endividamento)
           - 0.025*score - 0.035*estabilidade
           + 0.0014*comprometimento*(20 - estabilidade)  # renda comprometida E instavel
           + 0.00050*valor_garantia*(100 - score)         # exposicao perigosa SO se score ruim
           + ruido
    P(inadimplente) = sigmoide(z);  inadimplente ~ Bernoulli(P)

Dois fenomenos tornam o problema NAO-LINEAR (e adequado a fuzzy):

1. Efeito em U na renda comprometida: o risco e MINIMO no uso moderado (~35%).
   Comprometimento muito ALTO = sobre-endividamento (risco alto); muito BAIXO =
   "thin file", cliente sem historico de credito avaliavel (risco moderado).
   Um modelo linear so consegue uma reta (monotona) e erra os dois extremos.
2. Inversao de sinal: alta exposicao (valor/garantia) so e perigosa quando o
   score e ruim; para bom pagador e quase inofensiva.

Esses efeitos sao naturais para regras fuzzy (3 termos por variavel + AND dos
antecedentes), mas um modelo puramente linear -- incluindo a Regressao Logistica
com as 4 variaveis cruas -- NAO os representa. E o que justifica, de forma honesta,
o uso da logica fuzzy neste problema.
"""
import os

import numpy as np
import pandas as pd

from src.sistema_credito import COLUNAS_ENTRADA

DIR_DADOS = os.path.dirname(os.path.abspath(__file__))
CAMINHO_TREINO = os.path.join(DIR_DADOS, "credito_treino.csv")
CAMINHO_TESTE = os.path.join(DIR_DADOS, "credito_teste.csv")

SEED_DADOS = 42
N_TREINO = 700
N_TESTE = 300
COLUNA_ALVO = "inadimplente"


def _sigmoide(z):
    return 1.0 / (1.0 + np.exp(-z))


def _amostrar_features(n, rng):
    comprometimento = np.clip(rng.beta(2.0, 3.0, n) * 100.0, 0, 100)      # media ~40%
    score = np.clip(rng.beta(3.0, 2.0, n) * 100.0, 0, 100)               # media ~60
    estabilidade = np.clip(rng.gamma(2.0, 3.0, n), 0, 20)                # media ~6 anos
    valor_garantia = np.clip(rng.normal(70.0, 25.0, n), 0, 150)         # media ~70%
    return comprometimento, score, estabilidade, valor_garantia


def _rotular(comprometimento, score, estabilidade, valor_garantia, rng, b0=-1.4):
    ruido = rng.normal(0.0, 0.5, len(comprometimento))
    # efeito em U: risco minimo no uso moderado (~35%), sobe nos dois extremos
    u_comp = 0.0009 * (comprometimento - 35.0) ** 2
    linear = (-0.025 * score - 0.035 * estabilidade)
    # 'valor_garantia' so atua via interacao (efeito muda de sinal com o score)
    interacao = (0.0014 * comprometimento * (20.0 - estabilidade)
                 + 0.00050 * valor_garantia * (100.0 - score))
    z = b0 + u_comp + linear + interacao + ruido
    prob = _sigmoide(z)
    return (rng.random(len(prob)) < prob).astype(int)


def gerar(n, rng):
    comp, score, est, vg = _amostrar_features(n, rng)
    y = _rotular(comp, score, est, vg, rng)
    df = pd.DataFrame({
        "comprometimento": np.round(comp, 2),
        "score": np.round(score, 2),
        "estabilidade": np.round(est, 2),
        "valor_garantia": np.round(vg, 2),
        COLUNA_ALVO: y,
    })
    return df


def gerar_e_salvar():
    rng = np.random.default_rng(SEED_DADOS)
    df_treino = gerar(N_TREINO, rng)
    df_teste = gerar(N_TESTE, rng)
    df_treino.to_csv(CAMINHO_TREINO, index=False)
    df_teste.to_csv(CAMINHO_TESTE, index=False)
    print(f"Treino: {len(df_treino)} amostras | inadimplencia = "
          f"{df_treino[COLUNA_ALVO].mean():.1%} -> {CAMINHO_TREINO}")
    print(f"Teste : {len(df_teste)} amostras | inadimplencia = "
          f"{df_teste[COLUNA_ALVO].mean():.1%} -> {CAMINHO_TESTE}")
    return df_treino, df_teste


def carregar_dados():
    """Carrega (X_treino, y_treino, X_teste, y_teste) na ordem de COLUNAS_ENTRADA.

    Gera os arquivos automaticamente se ainda nao existirem.
    """
    if not (os.path.exists(CAMINHO_TREINO) and os.path.exists(CAMINHO_TESTE)):
        gerar_e_salvar()
    df_tr = pd.read_csv(CAMINHO_TREINO)
    df_te = pd.read_csv(CAMINHO_TESTE)
    X_tr = df_tr[COLUNAS_ENTRADA].to_numpy(dtype=float)
    y_tr = df_tr[COLUNA_ALVO].to_numpy(dtype=int)
    X_te = df_te[COLUNAS_ENTRADA].to_numpy(dtype=float)
    y_te = df_te[COLUNA_ALVO].to_numpy(dtype=int)
    return X_tr, y_tr, X_te, y_te


if __name__ == "__main__":
    gerar_e_salvar()
