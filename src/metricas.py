"""Metricas de avaliacao (implementadas do zero, sem sklearn).

A metrica PRINCIPAL do projeto e a AUC (area sob a curva ROC), pois mede o quanto
o risco continuo produzido pelo sistema fuzzy *ordena* corretamente inadimplentes
acima de bons pagadores -- independentemente de um limiar especifico. E tambem a
funcao de aptidao do otimizador (Parte 2).

Tambem calculamos acuracia, precisao, revocacao, F1 e matriz de confusao para um
limiar de decisao, para a leitura como produto (Parte 1).
"""
import numpy as np


def _rankdata(a):
    """Ranks 1..n com media em caso de empate (equivalente a scipy.stats.rankdata)."""
    a = np.asarray(a, dtype=float)
    n = len(a)
    order = a.argsort(kind="mergesort")
    ranks = np.empty(n, dtype=float)
    ranks[order] = np.arange(1, n + 1, dtype=float)
    sorted_a = a[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return ranks


def auc(y_true, scores):
    """Area sob a curva ROC via estatistica de Mann-Whitney."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    pos = y_true == 1
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = _rankdata(scores)
    soma_ranks_pos = ranks[pos].sum()
    return (soma_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def classificar(scores, limiar):
    """Converte scores continuos em rotulos 0/1 dado um limiar."""
    return (np.asarray(scores, dtype=float) >= limiar).astype(int)


def matriz_confusao(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    vp = int(((y_true == 1) & (y_pred == 1)).sum())
    vn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return {"VP": vp, "VN": vn, "FP": fp, "FN": fn}


def metricas_classificacao(y_true, scores, limiar):
    """Dicionario com as principais metricas para um dado limiar."""
    y_pred = classificar(scores, limiar)
    cm = matriz_confusao(y_true, y_pred)
    vp, vn, fp, fn = cm["VP"], cm["VN"], cm["FP"], cm["FN"]
    total = vp + vn + fp + fn
    acuracia = (vp + vn) / total if total else 0.0
    precisao = vp / (vp + fp) if (vp + fp) else 0.0
    revocacao = vp / (vp + fn) if (vp + fn) else 0.0
    f1 = (2 * precisao * revocacao / (precisao + revocacao)
          if (precisao + revocacao) else 0.0)
    return {
        "auc": auc(y_true, scores),
        "acuracia": acuracia,
        "precisao": precisao,
        "revocacao": revocacao,
        "f1": f1,
        "matriz": cm,
    }


def resumo_texto(nome, y_true, scores, limiar):
    m = metricas_classificacao(y_true, scores, limiar)
    return (f"{nome:>24s} | AUC={m['auc']:.3f} | acc={m['acuracia']:.3f} "
            f"| F1={m['f1']:.3f} | prec={m['precisao']:.3f} | rev={m['revocacao']:.3f}")
