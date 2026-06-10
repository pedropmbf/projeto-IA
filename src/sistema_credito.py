"""Definicao do sistema fuzzy de avaliacao de risco de credito (Parte 1).

Variaveis de ENTRADA (4):
  - comprometimento : % da renda mensal ja comprometida com dividas        [0, 100]
  - score           : score de credito/historico (0 = pessimo, 100 = otimo) [0, 100]
  - estabilidade    : tempo de emprego/relacionamento bancario, em anos      [0, 20]
  - valor_garantia  : valor solicitado em relacao a garantia oferecida (%)   [0, 150]

Variavel de SAIDA (1):
  - risco           : risco de inadimplencia (0 = baixissimo, 100 = altissimo) [0, 100]

Parametrizacao das particoes
-----------------------------
Cada variavel tem 3 termos linguisticos construidos a partir de 3 "picos"
(p0 < p1 < p2). Isso garante uma particao fuzzy com cobertura total e
sobreposicao por construcao -- e da ao motor evolutivo (Parte 2) um conjunto
pequeno e *sempre valido* de parametros para otimizar:

    termo_baixo = triangular(lo, lo, p1)   (ombro a esquerda)
    termo_medio = triangular(p0, p1, p2)
    termo_alto  = triangular(p1, hi, hi)   (ombro a direita)
"""
from src.fuzzy.variaveis import FuncaoPertinencia, VariavelLinguistica
from src.fuzzy.regras import Regra
from src.fuzzy.motor import SistemaFuzzyMamdani

# --------------------------------------------------------------------------- #
# Especificacao das variaveis (universo, unidade, termos e picos "expert")
# --------------------------------------------------------------------------- #
ESPEC_ENTRADAS = {
    "comprometimento": {
        "universo": (0.0, 100.0),
        "unidade": "% da renda",
        "termos": ["Baixo", "Medio", "Alto"],
        "picos": [30.0, 50.0, 70.0],
    },
    "score": {
        "universo": (0.0, 100.0),
        "unidade": "pontos (0-100)",
        "termos": ["Ruim", "Regular", "Bom"],
        "picos": [35.0, 55.0, 75.0],
    },
    "estabilidade": {
        "universo": (0.0, 20.0),
        "unidade": "anos",
        "termos": ["Curta", "Media", "Longa"],
        "picos": [4.0, 8.0, 12.0],
    },
    "valor_garantia": {
        "universo": (0.0, 150.0),
        "unidade": "% valor/garantia",
        "termos": ["Baixo", "Medio", "Alto"],
        "picos": [45.0, 75.0, 105.0],
    },
}

ESPEC_SAIDA = {
    "nome": "risco",
    "universo": (0.0, 100.0),
    "unidade": "0-100",
    "termos": ["Baixo", "Medio", "Alto"],
    "picos": [30.0, 50.0, 70.0],
}

# Ordem canonica das variaveis (entradas + saida) -- usada pela codificacao.
ORDEM_VARIAVEIS = list(ESPEC_ENTRADAS.keys()) + [ESPEC_SAIDA["nome"]]

# --------------------------------------------------------------------------- #
# Base de regras (22 regras) -- conhecimento de dominio sobre risco de credito
# --------------------------------------------------------------------------- #
REGRAS_ESPEC = [
    # score x comprometimento (nucleo da decisao)
    ({"score": "Bom", "comprometimento": "Baixo"}, "Baixo"),
    ({"score": "Bom", "comprometimento": "Medio"}, "Baixo"),
    ({"score": "Bom", "comprometimento": "Alto"}, "Medio"),
    ({"score": "Regular", "comprometimento": "Baixo"}, "Baixo"),
    ({"score": "Regular", "comprometimento": "Medio"}, "Medio"),
    ({"score": "Regular", "comprometimento": "Alto"}, "Alto"),
    ({"score": "Ruim", "comprometimento": "Baixo"}, "Medio"),
    ({"score": "Ruim", "comprometimento": "Medio"}, "Alto"),
    ({"score": "Ruim", "comprometimento": "Alto"}, "Alto"),
    # estabilidade
    ({"estabilidade": "Curta", "score": "Ruim"}, "Alto"),
    ({"estabilidade": "Longa", "score": "Bom"}, "Baixo"),
    ({"estabilidade": "Curta", "comprometimento": "Alto"}, "Alto"),
    # exposicao (valor solicitado vs garantia)
    ({"valor_garantia": "Alto", "score": "Ruim"}, "Alto"),
    ({"valor_garantia": "Alto", "comprometimento": "Alto"}, "Alto"),
    ({"valor_garantia": "Baixo", "score": "Bom"}, "Baixo"),
    ({"valor_garantia": "Medio", "score": "Regular"}, "Medio"),
    ({"estabilidade": "Longa", "comprometimento": "Baixo"}, "Baixo"),
    # interacao de inversao de sinal: alta exposicao e' tolerada por bom pagador
    ({"valor_garantia": "Alto", "score": "Bom"}, "Baixo"),
    # estabilidade longa mitiga renda comprometida
    ({"comprometimento": "Alto", "estabilidade": "Longa"}, "Medio"),
    # efeito "thin-file": uso de credito muito BAIXO com sinais fracos eleva o risco
    ({"comprometimento": "Baixo", "estabilidade": "Curta"}, "Medio"),
    ({"comprometimento": "Baixo", "valor_garantia": "Alto"}, "Medio"),
    # regra com 3 antecedentes (caso intermediario)
    ({"estabilidade": "Media", "score": "Regular", "comprometimento": "Medio"}, "Medio"),
]

N_REGRAS = len(REGRAS_ESPEC)

# --------------------------------------------------------------------------- #
# Faixas de decisao (transformam o risco continuo em acao de credito)
# --------------------------------------------------------------------------- #
LIMIAR_INADIMPLENCIA = 50.0  # risco >= 50 -> classifica como "inadimplente provavel"
FAIXAS_DECISAO = [
    (0.0, 35.0, "APROVAR"),
    (35.0, 65.0, "REVISAR"),
    (65.0, 100.0, "NEGAR"),
]


def decidir(risco):
    """Mapeia o risco (0-100) para uma acao de credito."""
    for lo, hi, acao in FAIXAS_DECISAO:
        if lo <= risco <= hi:
            return acao
    return "NEGAR"


# --------------------------------------------------------------------------- #
# Construcao das variaveis e do sistema fuzzy
# --------------------------------------------------------------------------- #
def _construir_variavel(nome, espec, picos=None, n_pontos=51):
    lo, hi = espec["universo"]
    p0, p1, p2 = picos if picos is not None else espec["picos"]
    t_baixo, t_medio, t_alto = espec["termos"]
    termos = {
        t_baixo: FuncaoPertinencia("tri", [lo, lo, p1], rotulo=t_baixo),
        t_medio: FuncaoPertinencia("tri", [p0, p1, p2], rotulo=t_medio),
        t_alto: FuncaoPertinencia("tri", [p1, hi, hi], rotulo=t_alto),
    }
    return VariavelLinguistica(nome, (lo, hi), termos,
                               unidade=espec.get("unidade", ""), n_pontos=n_pontos)


def criar_sistema_credito(picos_por_variavel=None, pesos=None, t_norma="min", n_pontos=51):
    """Constroi o SistemaFuzzyMamdani de credito.

    picos_por_variavel: dict {nome_variavel: [p0, p1, p2]} para sobrescrever os
                        picos "expert" (usado pelo otimizador). Se None, usa o
                        sistema expert padrao.
    pesos             : lista com N_REGRAS pesos (em [0,1]). Se None, todos = 1.0.
    """
    picos_por_variavel = picos_por_variavel or {}
    pesos = pesos if pesos is not None else [1.0] * N_REGRAS

    entradas = {}
    for nome, espec in ESPEC_ENTRADAS.items():
        entradas[nome] = _construir_variavel(
            nome, espec, picos=picos_por_variavel.get(nome), n_pontos=n_pontos)

    saida = _construir_variavel(
        ESPEC_SAIDA["nome"], ESPEC_SAIDA,
        picos=picos_por_variavel.get(ESPEC_SAIDA["nome"]), n_pontos=n_pontos)

    regras = [
        Regra(antecedente, (ESPEC_SAIDA["nome"], termo_saida), peso=pesos[i])
        for i, (antecedente, termo_saida) in enumerate(REGRAS_ESPEC)
    ]
    return SistemaFuzzyMamdani(entradas, saida, regras, t_norma=t_norma)


# Ordem das colunas de entrada esperada pelos dados/inferencia em lote.
COLUNAS_ENTRADA = list(ESPEC_ENTRADAS.keys())
