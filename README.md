# Sistema Fuzzy-Evolutivo para Avaliação de Risco de Crédito

> Projeto integrado das duas partes da AV2 de **Inteligência Artificial e Computacional (0700M8)** — CESUPA, Prof. Daniel Leal Souza, semestre 01/2026.
>
> - **Parte 1 — Sistemas de Controle Fuzzy** (Opção B: Aplicação/Produto, modelo Mamdani)
> - **Parte 2 — IA Evolutiva e Computação Bioinspirada** (Protótipo com motor evolutivo AG e PSO)

| | |
|---|---|
| **Disciplina** | Inteligência Artificial e Computacional (0700M8) |
| **Turma** | CC5MA / CC5NA *(preencher)* |
| **Equipe (3 integrantes)** | *Pedro Paulo Bezerra — 24070313* · *YURI MONTEIRO ALENCAR AGUIAR — 24070309* · *JOAO VITOR RATH DE SOUZA FRANCO — 24070338*|
| **Parte 1 — Modalidade** | Opção B (Aplicação/Produto) · Inferência **Mamdani** |
| **Parte 2 — Algoritmos** | **Algoritmo Genético (AG)** e **Otimização por Enxame de Partículas (PSO)** |
| **Repositório** | *https://github.com/pedropmbf/projeto-IA* |

---

## 1. Resumo da solução

O sistema avalia o **risco de inadimplência** de um solicitante de crédito a partir de quatro
variáveis financeiras, usando um **controlador fuzzy Mamdani**. O motor fuzzy transforma o risco
em uma **decisão de crédito** (Aprovar / Revisar / Negar).

A qualidade de um sistema fuzzy depende fortemente do ajuste das funções de pertinência. Em vez de
ajustá-las manualmente, o projeto usa **Computação Evolutiva** (AG e PSO) para **otimizar
automaticamente os parâmetros do sistema fuzzy** maximizando o seu poder de discriminação (AUC) sobre
uma base de dados rotulada. Esse acoplamento é exatamente a **integração Fuzzy–Evolutiva**: o
*próprio sistema fuzzy é a função de aptidão* do otimizador.

```
  Entradas do cliente ─► [ MOTOR FUZZY MAMDANI ] ─► risco (0–100) ─► Decisão (Aprovar/Revisar/Negar)
                               ▲
                               │ parâmetros (centros/larguras das pertinências + pesos das regras)
                               │
                         [ AG / PSO ]  ◄── aptidão = AUC do fuzzy sobre dados rotulados
```

### O que cada parte entrega
- **Parte 1 (Fuzzy):** o motor Mamdani funcional, 4 entradas + 1 saída, 22 regras, superfícies de
  controle, cenários de teste e comparação com baseline. Entregável **independente**.
- **Parte 2 (Evolutiva):** o motor AG/PSO que otimiza o fuzzy, com 5+ execuções por semente, curvas de
  convergência, comparação AG × PSO × busca aleatória × sem otimização.
- **Pontuação extra (ambas as laudas):** otimização de parâmetros fuzzy por AG/PSO (Parte 1),
  integração Fuzzy–Evolutiva (Parte 2, Alt. 2) e dashboard como produto avançado (Parte 2, Alt. 1).

---

## 2. Tecnologias

- **Python 3.10+**
- `numpy` — vetorização do motor fuzzy e dos algoritmos
- `pandas` — manipulação dos dados
- `matplotlib` — gráficos, superfícies de controle e curvas de convergência
- `streamlit` — dashboard interativo (produto)
- `scikit-learn` — **apenas** o baseline de Regressão Logística
- `pytest` — testes automatizados

> O **motor fuzzy** (Mamdani: fuzzificação, inferência, agregação, defuzzificação por centroide) e os
> **algoritmos evolutivos** (AG e PSO) foram **implementados do zero**, sem biblioteca pronta de fuzzy
> ou de otimização — para garantir domínio conceitual e controle total da parametrização.

---

## 3. Instalação

```bash
# 1. Clonar o repositório
git clone https://github.com/pedropmbf/projeto-IA
cd projeto-IA

# 2. (Opcional) criar ambiente virtual
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

# 3. Instalar dependências
pip install -r requirements.txt
```

---

## 4. Execução (fluxo principal)

```bash
# 1) Gerar os dados de exemplo (treino + teste, reprodutíveis por seed)
python -m data.gerar_dados

# 2) PARTE 1 — Sistema fuzzy: cenários de teste + superfícies de controle
python -m experimentos.exp_parte1_fuzzy

# 3) PARTE 2 — Otimização evolutiva: AG vs PSO vs baselines (5 sementes)
python -m experimentos.exp_parte2_otimizacao

# 4) Dashboard interativo (produto)
streamlit run app/dashboard.py
```

Os resultados (CSVs, tabelas e PNGs) são gravados em [`experimentos/resultados/`](experimentos/resultados/).

### Reproduzir os testes
```bash
pytest -v
```

---

## 5. Estrutura do repositório

```
projeto-IA/
├── README.md                  # este arquivo
├── requirements.txt
├── data/
│   ├── gerar_dados.py         # gerador de dados sintéticos rotulados (seed fixa)
│   ├── credito_treino.csv     # base de treino (gerada)
│   └── credito_teste.csv      # base de teste (gerada)
├── src/
│   ├── fuzzy/                 # MOTOR FUZZY (Parte 1)
│   │   ├── pertinencia.py     # funções de pertinência (triangular/trapezoidal/gaussiana)
│   │   ├── variaveis.py       # variável linguística + partição
│   │   ├── regras.py          # representação de regra e base de regras
│   │   └── motor.py           # inferência Mamdani (single + vetorizada)
│   ├── sistema_credito.py     # define as 4 variáveis, partições e 22 regras do crédito
│   ├── metricas.py            # acurácia, F1, AUC, matriz de confusão
│   └── evolutivo/             # MOTOR EVOLUTIVO (Parte 2)
│       ├── codificacao.py     # cromossomo <-> parâmetros fuzzy (encode/decode/reparo)
│       ├── aptidao.py         # função de aptidão (desempenho do fuzzy nos dados)
│       ├── ag.py              # Algoritmo Genético (real-coded)
│       ├── pso.py             # Particle Swarm Optimization
│       └── baselines.py       # busca aleatória, fuzzy padrão, regressão logística
├── experimentos/
│   ├── exp_parte1_fuzzy.py        # evidências da Parte 1 (fuzzy)
│   ├── exp_parte2_otimizacao.py   # AG × PSO × baselines (5 sementes)
│   ├── exp_formas_pertinencia.py  # demo: formas de pertinência (tri/trap/gauss)
│   ├── demo_ao_vivo.py            # demo ao vivo: AG/PSO otimizando (saída por geração)
│   └── resultados/            # saídas (gráficos, CSVs) — versionadas
├── tests/                     # testes pytest
├── app/
│   └── dashboard.py           # Streamlit
└── docs/
    ├── parte1_relatorio.md    # fonte do PDF técnico — Parte 1
    ├── parte2_relatorio.md    # fonte do PDF técnico — Parte 2
    ├── declaracao_ia.md       # declaração obrigatória de uso de IA
    ├── roteiro_demo.md        # roteiro da demonstração ao vivo (terminal + dashboard)
    └── checklist_entrega.md   # checklist dos requisitos das laudas
```

---

## 6. Declaração de uso de IA

Ver [`docs/declaracao_ia.md`](docs/declaracao_ia.md). Em resumo: IA generativa foi usada como apoio à
escrita de código e documentação, com **revisão, execução e validação humana** de todo o material
entregue.

---

## 7. Referências principais

Ver seções de referências em [`docs/parte1_relatorio.md`](docs/parte1_relatorio.md) e
[`docs/parte2_relatorio.md`](docs/parte2_relatorio.md). Destaques: Zadeh (1965), Mamdani & Assilian
(1975), Holland (1975), Kennedy & Eberhart (1995), Cordón et al. (2001 — *Genetic Fuzzy Systems*).
