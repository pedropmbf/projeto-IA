"""Variaveis linguisticas e funcoes de pertinencia parametrizadas."""
import numpy as np

from src.fuzzy import pertinencia as P


class FuncaoPertinencia:
    """Encapsula uma funcao de pertinencia (tipo + parametros).

    tipo: 'tri' (a,b,c) | 'trap' (a,b,c,d) | 'gauss' (media, sigma)
    """

    def __init__(self, tipo, params, rotulo=None):
        self.tipo = tipo
        self.params = [float(p) for p in params]
        self.rotulo = rotulo

    def grau(self, x):
        if self.tipo == "tri":
            return P.triangular(x, *self.params)
        if self.tipo == "trap":
            return P.trapezoidal(x, *self.params)
        if self.tipo == "gauss":
            return P.gaussiana(x, *self.params)
        raise ValueError(f"Tipo de pertinencia desconhecido: {self.tipo}")

    def __repr__(self):
        return f"FP({self.tipo}, {self.params})"


class VariavelLinguistica:
    """Variavel fuzzy: nome, universo de discurso e termos linguisticos."""

    def __init__(self, nome, universo, termos, unidade="", n_pontos=51):
        self.nome = nome
        self.lo, self.hi = float(universo[0]), float(universo[1])
        self.termos = termos  # dict: nome_termo -> FuncaoPertinencia
        self.unidade = unidade
        self.n_pontos = n_pontos

    def grade(self):
        """Discretizacao do universo (usada na defuzzificacao e nos graficos)."""
        return np.linspace(self.lo, self.hi, self.n_pontos)

    def fuzzificar(self, x):
        """Grau de pertinencia de x em cada termo (entrada limitada ao universo)."""
        xc = np.clip(x, self.lo, self.hi)
        return {t: fp.grau(xc) for t, fp in self.termos.items()}

    def nomes_termos(self):
        return list(self.termos.keys())

    def __repr__(self):
        return f"VariavelLinguistica({self.nome}, [{self.lo},{self.hi}], {self.nomes_termos()})"
