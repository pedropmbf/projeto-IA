"""Funcao de aptidao = desempenho do sistema fuzzy nos dados rotulados.

ESTA E A INTEGRACAO FUZZY-EVOLUTIVA (Parte 2, Alternativa 2): o proprio sistema
fuzzy e a funcao de fitness do otimizador. Cada cromossomo vira um sistema fuzzy;
o sistema pontua a base de treino; a aptidao e a AUC dessas pontuacoes contra os
rotulos reais. Maximizar a AUC = encontrar as funcoes de pertinencia e os pesos de
regra que melhor ordenam o risco de inadimplencia.
"""
import numpy as np

from src.evolutivo.codificacao import construir_sistema
from src.metricas import auc


class FuncaoAptidao:
    def __init__(self, X, y, n_pontos=51, t_norma="min"):
        self.X = np.asarray(X, dtype=float)
        self.y = np.asarray(y, dtype=int)
        self.n_pontos = n_pontos
        self.t_norma = t_norma
        self.n_avaliacoes = 0  # contador (metrica de custo computacional)

    def __call__(self, genoma):
        self.n_avaliacoes += 1
        sistema = construir_sistema(genoma, n_pontos=self.n_pontos, t_norma=self.t_norma)
        scores = sistema.inferir_lote(self.X)
        return auc(self.y, scores)

    def reset_contador(self):
        self.n_avaliacoes = 0
