"""Motor de inferencia fuzzy Mamdani.

Etapas implementadas (Parte 1):
  1. Fuzzificacao  : grau de pertinencia das entradas em cada termo.
  2. Ativacao      : forca de cada regra = t-norma (min ou produto) dos antecedentes x peso.
  3. Implicacao    : recorta (min) a pertinencia do termo de saida pela forca da regra.
  4. Agregacao     : combina as regras pela s-norma (max).
  5. Defuzzificacao: centroide (centro de gravidade) do conjunto agregado.

O metodo `inferir_lote` processa N amostras de uma vez (vetorizado), o que e
essencial para a Parte 2: o otimizador avalia a base inteira a cada geracao.
"""
import numpy as np


class SistemaFuzzyMamdani:
    def __init__(self, entradas, saida, regras, t_norma="min"):
        # entradas: dict {nome: VariavelLinguistica}
        # saida   : VariavelLinguistica
        # regras  : lista de Regra
        self.entradas = entradas
        self.saida = saida
        self.regras = regras
        self.t_norma = t_norma
        self.ordem_entradas = list(entradas.keys())

        # Pre-computa a grade de saida e a pertinencia de cada termo de saida
        # sobre essa grade (nao muda durante a inferencia).
        self._y = saida.grade()
        self._mu_saida = {t: fp.grau(self._y) for t, fp in saida.termos.items()}

    # ----------------------------------------------------------------- interno
    def _t_norma(self, arrays):
        out = arrays[0]
        if self.t_norma == "prod":
            for a in arrays[1:]:
                out = out * a
        else:  # 'min' (padrao Mamdani)
            for a in arrays[1:]:
                out = np.minimum(out, a)
        return out

    def _inferir_arrays(self, X):
        """X: (N, n_entradas) na ordem de self.ordem_entradas.
        Retorna (saida_crisp (N,), agregado (N,G), ativacoes (N,R))."""
        N = X.shape[0]

        # 1. Fuzzificacao de cada coluna de entrada
        graus = {}
        for j, nome in enumerate(self.ordem_entradas):
            var = self.entradas[nome]
            col = np.clip(X[:, j], var.lo, var.hi)
            for t, fp in var.termos.items():
                graus[(nome, t)] = fp.grau(col)

        y = self._y
        G = y.shape[0]
        agregado = np.zeros((N, G))
        ativacoes = np.zeros((N, len(self.regras)))

        for r, regra in enumerate(self.regras):
            # 2. Ativacao da regra
            antecedentes = [graus[(v, t)] for v, t in regra.antecedente.items()]
            forca = self._t_norma(antecedentes) * regra.peso  # (N,)
            ativacoes[:, r] = forca

            # 3. Implicacao (recorte do termo de saida) e 4. Agregacao (max)
            mu_out = self._mu_saida[regra.consequente[1]]      # (G,)
            recorte = np.minimum(forca[:, None], mu_out[None, :])  # (N,G)
            agregado = np.maximum(agregado, recorte)

        # 5. Defuzzificacao por centroide
        soma = agregado.sum(axis=1)
        meio = (self.saida.lo + self.saida.hi) / 2.0
        seguro = np.where(soma > 1e-9, soma, 1.0)
        centro = (agregado * y[None, :]).sum(axis=1) / seguro
        centro = np.where(soma > 1e-9, centro, meio)  # nenhuma regra disparou -> meio
        return centro, agregado, ativacoes

    # ------------------------------------------------------------------ publico
    def inferir_lote(self, X):
        """Saida crisp para um lote de amostras. X: (N, n_entradas) ou (n_entradas,)."""
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[None, :]
        centro, _, _ = self._inferir_arrays(X)
        return centro

    def inferir(self, valores, explicar=False):
        """Inferencia de uma amostra.

        valores: dict {nome_variavel: valor}.
        Se explicar=True, devolve dict com ativacoes e conjunto agregado (para o
        dashboard e a explicabilidade).
        """
        X = np.array([[valores[n] for n in self.ordem_entradas]], dtype=float)
        centro, agregado, ativacoes = self._inferir_arrays(X)
        if not explicar:
            return float(centro[0])
        return {
            "saida": float(centro[0]),
            "ativacoes": {i: float(ativacoes[0, i]) for i in range(len(self.regras))},
            "agregado": agregado[0],
            "grade_saida": self._y,
        }
