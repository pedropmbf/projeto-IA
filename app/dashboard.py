"""Dashboard interativo do Sistema Fuzzy-Evolutivo de Risco de Credito.

Produto (Parte 1 / Parte 2): o usuario insere os dados de um cliente, escolhe o
modelo (fuzzy expert ou fuzzy otimizado por AG/PSO), executa a avaliacao e visualiza
o risco, a decisao de credito, as regras acionadas e o motor evolutivo em acao.

Execucao:
    streamlit run app/dashboard.py
"""
import os
import sys

# garante o projeto no path (streamlit executa a partir da pasta app/)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from data.gerar_dados import carregar_dados
from src.evolutivo.ag import algoritmo_genetico
from src.evolutivo.aptidao import FuncaoAptidao
from src.evolutivo.codificacao import construir_sistema, vetor_expert
from src.evolutivo.pso import pso
from src.fuzzy.regras import tabela_regras
from src.metricas import auc, metricas_classificacao
from src.sistema_credito import (COLUNAS_ENTRADA, ESPEC_ENTRADAS, ESPEC_SAIDA,
                                 FAIXAS_DECISAO, LIMIAR_INADIMPLENCIA,
                                 criar_sistema_credito, decidir)

RESULT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "experimentos", "resultados")

st.set_page_config(page_title="Risco de Credito Fuzzy-Evolutivo", page_icon="💳", layout="wide")


# --------------------------------------------------------------------------- #
# Utilidades
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def carregar_base():
    return carregar_dados()


def carregar_genoma_otimizado():
    caminho = os.path.join(RESULT_DIR, "melhor_genoma.csv")
    if os.path.exists(caminho):
        return pd.read_csv(caminho)["valor"].to_numpy()
    return None


def info_otimizado():
    caminho = os.path.join(RESULT_DIR, "melhor_genoma_info.txt")
    if os.path.exists(caminho):
        with open(caminho, encoding="utf-8") as f:
            return f.read().strip()
    return ""


def cor_decisao(acao):
    return {"APROVAR": "🟢", "REVISAR": "🟡", "NEGAR": "🔴"}.get(acao, "")


def plot_pertinencias(sistema):
    variaveis = list(sistema.entradas.values()) + [sistema.saida]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6))
    for ax, var in zip(axes.ravel(), variaveis):
        x = np.linspace(var.lo, var.hi, 300)
        for termo, fp in var.termos.items():
            ax.plot(x, fp.grau(x), label=termo, linewidth=2)
        ax.set_title(f"{var.nome} ({var.unidade})", fontsize=9)
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    for ax in axes.ravel()[len(variaveis):]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def plot_agregado(explicacao, lo, hi):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    y = explicacao["grade_saida"]
    ax.fill_between(y, explicacao["agregado"], color="tab:blue", alpha=0.4)
    ax.plot(y, explicacao["agregado"], color="tab:blue")
    ax.axvline(explicacao["saida"], color="red", linewidth=2,
               label=f"risco (centroide) = {explicacao['saida']:.1f}")
    for ini, fim, _ in FAIXAS_DECISAO:
        ax.axvspan(ini, fim, alpha=0.04, color="gray")
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("risco (0-100)")
    ax.set_ylabel("pertinencia agregada")
    ax.set_title("Defuzzificacao (conjunto agregado + centroide)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def mostrar_figura(fig):
    """Renderiza a figura no Streamlit e a fecha (evita acumulo de figuras
    abertas na memoria a cada rerun -- matplotlib avisa a partir de 20)."""
    st.pyplot(fig)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Cabecalho e barra lateral
# --------------------------------------------------------------------------- #
st.title("💳 Avaliação de Risco de Crédito — Sistema Fuzzy-Evolutivo")
st.caption("Parte 1 (motor fuzzy Mamdani) + Parte 2 (otimização por AG/PSO) — "
           "CESUPA · Inteligência Artificial e Computacional")

if "genoma_usuario" not in st.session_state:
    st.session_state.genoma_usuario = None

with st.sidebar:
    st.header("Dados do cliente")
    valores = {}
    for nome, espec in ESPEC_ENTRADAS.items():
        lo, hi = espec["universo"]
        valores[nome] = st.slider(f"{nome} ({espec['unidade']})",
                                   float(lo), float(hi), float((lo + hi) / 2))

    st.header("Modelo")
    opcoes = ["Fuzzy Expert (sem otimização)", "Fuzzy Otimizado (melhor salvo)"]
    if st.session_state.genoma_usuario is not None:
        opcoes.append("Fuzzy Otimizado (sessão atual)")
    escolha = st.radio("Selecione o modelo:", opcoes)
    t_norma = st.selectbox("t-norma (operador E)", ["min", "prod"], index=0)


# seleciona o sistema conforme o modelo escolhido
def sistema_selecionado():
    if escolha.startswith("Fuzzy Expert"):
        return criar_sistema_credito(t_norma=t_norma, n_pontos=201), "expert"
    if "sessão atual" in escolha and st.session_state.genoma_usuario is not None:
        return construir_sistema(st.session_state.genoma_usuario, n_pontos=201, t_norma=t_norma), "sessao"
    g = carregar_genoma_otimizado()
    if g is None:
        st.sidebar.warning("Nenhum genoma otimizado salvo. Rode a Parte 2 ou a aba 'Otimização'. "
                           "Usando o modelo expert.")
        return criar_sistema_credito(t_norma=t_norma, n_pontos=201), "expert"
    return construir_sistema(g, n_pontos=201, t_norma=t_norma), "salvo"


sistema, fonte = sistema_selecionado()

aba_aval, aba_modelo, aba_otim, aba_lote = st.tabs(
    ["🧮 Avaliação do cliente", "📐 Modelo fuzzy", "🧬 Otimização evolutiva", "📊 Avaliação em lote"])

# --------------------------------------------------------------------------- #
# Aba 1 — Avaliacao do cliente
# --------------------------------------------------------------------------- #
with aba_aval:
    exp = sistema.inferir(valores, explicar=True)
    risco = exp["saida"]
    acao = decidir(risco)

    c1, c2, c3 = st.columns(3)
    c1.metric("Risco de inadimplência", f"{risco:.1f} / 100")
    c2.metric("Decisão de crédito", f"{cor_decisao(acao)} {acao}")
    c3.metric("Modelo em uso", {"expert": "Expert", "salvo": "Otimizado (salvo)",
                                 "sessao": "Otimizado (sessão)"}.get(fonte, fonte))

    if acao == "APROVAR":
        st.success("Cliente de baixo risco — crédito recomendado.")
    elif acao == "REVISAR":
        st.warning("Risco intermediário — encaminhar para análise manual / garantias adicionais.")
    else:
        st.error("Alto risco de inadimplência — crédito não recomendado.")

    col_a, col_b = st.columns([1.1, 1])
    with col_a:
        mostrar_figura(plot_agregado(exp, sistema.saida.lo, sistema.saida.hi))
    with col_b:
        st.subheader("Pertinência das entradas")
        linhas = []
        for nome in COLUNAS_ENTRADA:
            graus = sistema.entradas[nome].fuzzificar(valores[nome])
            for termo, g in graus.items():
                if g > 1e-3:
                    linhas.append({"variável": nome, "termo": termo, "pertinência": round(float(g), 2)})
        st.dataframe(pd.DataFrame(linhas), hide_index=True, width="stretch")

    st.subheader("Regras acionadas")
    ativas = [{"#": i + 1, "regra": sistema.regras[i].texto(), "ativação": round(v, 3)}
              for i, v in exp["ativacoes"].items() if v > 1e-3]
    ativas.sort(key=lambda r: -r["ativação"])
    if ativas:
        st.dataframe(pd.DataFrame(ativas), hide_index=True, width="stretch")
    else:
        st.info("Nenhuma regra significativamente acionada para esta combinação.")

# --------------------------------------------------------------------------- #
# Aba 2 — Modelo fuzzy
# --------------------------------------------------------------------------- #
with aba_modelo:
    st.subheader("Funções de pertinência")
    mostrar_figura(plot_pertinencias(sistema))
    st.subheader(f"Base de regras ({len(sistema.regras)} regras)")
    st.dataframe(pd.DataFrame(tabela_regras(sistema.regras)), hide_index=True,
                 width="stretch")

# --------------------------------------------------------------------------- #
# Aba 3 — Otimizacao evolutiva
# --------------------------------------------------------------------------- #
with aba_otim:
    st.write("Otimize os parâmetros do sistema fuzzy (funções de pertinência + pesos "
             "das regras) maximizando a AUC sobre a base de treino.")
    col1, col2, col3, col4 = st.columns(4)
    algo = col1.selectbox("Algoritmo", ["AG", "PSO"])
    pop = col2.slider("População / partículas", 10, 60, 30, step=5)
    ger = col3.slider("Gerações / iterações", 10, 60, 30, step=5)
    seed = col4.number_input("Semente", 0, 9999, 1, step=1)

    if st.button("🧬 Otimizar agora", type="primary"):
        X_tr, y_tr, X_te, y_te = carregar_base()
        apt = FuncaoAptidao(X_tr, y_tr, t_norma=t_norma)
        auc_exp_tr = apt(vetor_expert())
        with st.spinner(f"Executando {algo}..."):
            if algo == "AG":
                res = algoritmo_genetico(apt, tamanho_pop=pop, n_geracoes=ger, seed=int(seed))
            else:
                res = pso(apt, n_particulas=pop, n_iteracoes=ger, seed=int(seed))
        st.session_state.genoma_usuario = res["melhor_genoma"]

        sis_otim = construir_sistema(res["melhor_genoma"], t_norma=t_norma)
        auc_te_otim = auc(y_te, sis_otim.inferir_lote(X_te))
        auc_te_exp = auc(y_te, criar_sistema_credito(t_norma=t_norma).inferir_lote(X_te))

        m1, m2, m3 = st.columns(3)
        m1.metric("AUC treino (expert)", f"{auc_exp_tr:.3f}")
        m2.metric(f"AUC treino ({algo})", f"{res['melhor_aptidao']:.3f}",
                  delta=f"{res['melhor_aptidao'] - auc_exp_tr:+.3f}")
        m3.metric(f"AUC teste ({algo})", f"{auc_te_otim:.3f}",
                  delta=f"{auc_te_otim - auc_te_exp:+.3f} vs expert")

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(res["historico_melhor"], label=f"{algo} (melhor)", linewidth=2)
        ax.plot(res["historico_media"], label=f"{algo} (média)", alpha=0.6)
        ax.axhline(auc_exp_tr, color="red", linestyle="--", label="expert")
        ax.set_xlabel("geração / iteração")
        ax.set_ylabel("AUC (treino)")
        ax.set_title("Convergência")
        ax.legend()
        ax.grid(alpha=0.3)
        mostrar_figura(fig)
        st.success("Modelo otimizado salvo na sessão — selecione 'Fuzzy Otimizado (sessão atual)' "
                   "na barra lateral para usá-lo na avaliação.")

    info = info_otimizado()
    if info:
        st.caption("Melhor modelo salvo em disco (experimentos/resultados):")
        st.code(info)

# --------------------------------------------------------------------------- #
# Aba 4 — Avaliacao em lote
# --------------------------------------------------------------------------- #
with aba_lote:
    st.write("Avaliação do modelo selecionado sobre a base de **teste**.")
    X_tr, y_tr, X_te, y_te = carregar_base()
    scores = sistema.inferir_lote(X_te)
    m = metricas_classificacao(y_te, scores, LIMIAR_INADIMPLENCIA)
    cm = m["matriz"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("AUC", f"{m['auc']:.3f}")
    c2.metric("Acurácia", f"{m['acuracia']:.3f}")
    c3.metric("F1", f"{m['f1']:.3f}")
    c4.metric("Revocação", f"{m['revocacao']:.3f}")

    st.write(f"Matriz de confusão (limiar = {LIMIAR_INADIMPLENCIA:.0f}):")
    st.table(pd.DataFrame([[cm["VN"], cm["FP"]], [cm["FN"], cm["VP"]]],
                          index=["Real: bom", "Real: inadimplente"],
                          columns=["Prev: bom", "Prev: inadimplente"]))

    df = pd.DataFrame(X_te, columns=COLUNAS_ENTRADA)
    df["risco"] = np.round(scores, 1)
    df["decisão"] = [decidir(s) for s in scores]
    df["real"] = np.where(y_te == 1, "inadimplente", "bom")

    st.caption(f"{len(df)} clientes avaliados — exibindo os primeiros 50.")
    st.dataframe(df.head(50), hide_index=True, width="stretch")
    st.download_button(
        "⬇️ Baixar avaliação completa (CSV)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="avaliacao_lote.csv",
        mime="text/csv",
    )
