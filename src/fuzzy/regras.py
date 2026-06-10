"""Representacao de regras fuzzy (estilo Mamdani).

Uma regra tem a forma:
    SE (var_1 e' termo_1) E (var_2 e' termo_2) ... ENTAO (saida e' termo_saida)  [peso w]

O peso w em [0,1] pondera a forca de ativacao da regra; e um dos parametros que o
motor evolutivo (Parte 2) pode ajustar.
"""


class Regra:
    def __init__(self, antecedente, consequente, peso=1.0, descricao=""):
        # antecedente: dict {nome_variavel: nome_termo}
        # consequente: tupla (nome_variavel_saida, nome_termo)
        self.antecedente = dict(antecedente)
        self.consequente = tuple(consequente)
        self.peso = float(peso)
        self.descricao = descricao

    def texto(self):
        partes = [f"{v} e' {t}" for v, t in self.antecedente.items()]
        ant = " E ".join(partes)
        return f"SE {ant} ENTAO {self.consequente[0]} e' {self.consequente[1]} (peso={self.peso:.2f})"

    def __repr__(self):
        return self.texto()


def tabela_regras(regras):
    """Converte a base de regras numa lista de dicts (para exibir/exportar)."""
    linhas = []
    for i, r in enumerate(regras, start=1):
        linha = {"#": i}
        linha.update(r.antecedente)
        linha["=> RISCO"] = r.consequente[1]
        linha["peso"] = round(r.peso, 3)
        linhas.append(linha)
    return linhas
