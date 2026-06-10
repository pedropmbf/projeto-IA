# PARTE 2 — IA Evolutiva: Otimização do Sistema Fuzzy de Crédito por AG e PSO

**Disciplina:** Inteligência Artificial e Computacional (0700M8) · CESUPA · Prof. Daniel Leal Souza · 2026.1
**Modalidade:** Opção 2 — Protótipo de programa com motor evolutivo
**Algoritmos:** Algoritmo Genético (AG) e Otimização por Enxame de Partículas (PSO)
**Turma:** CC5MA / CC5NA *(preencher)*
**Equipe (3 integrantes):** *Pedro Paulo Bezerra — 24070313*, *Yuri Monteiro Alencar Aguiar — 24070309*, *João Vitor Rath de Souza Franco — 24070338*
**Repositório GitHub:** *https://github.com/pedropmbf/projeto-IA*

> PDF técnico da Parte 2. As figuras estão embutidas; os artefatos correspondentes ficam em `experimentos/resultados/`.

---

## 1. Resumo

A Parte 1 entregou um sistema fuzzy especialista cujos parâmetros (funções de pertinência e pesos de
regras) foram ajustados à mão. Este protótipo **otimiza automaticamente esses parâmetros** com
**Computação Evolutiva** — **Algoritmo Genético** e **PSO** — maximizando a capacidade de discriminação
(AUC) do sistema fuzzy sobre uma base rotulada. A **função de aptidão é o próprio sistema fuzzy**
(integração Fuzzy–Evolutiva). Em 5 execuções independentes, a melhor solução otimizada elevou a AUC de
teste de **0,760 (expert)** para **0,813 (+6,9%)**, e a média de AG/PSO (**0,790**) superou a busca
aleatória (0,776), a regressão logística (0,784) e o sistema expert.

---

## 2. Problema e público-alvo

- **Problema:** ajustar (calibrar) um sistema fuzzy de risco de crédito é um problema de **otimização**
  em espaço contínuo de alta dimensão, com função objetivo não diferenciável (AUC) — inviável de
  resolver manualmente ou por gradiente.
- **Decisão apoiada:** entregar ao analista/mesa de risco um modelo fuzzy **mais preciso**, mantendo a
  interpretabilidade da Parte 1.
- **Por que metaheurísticas:** a AUC do classificador fuzzy é **não convexa, não diferenciável e
  multimodal** em função dos 37 parâmetros; metaheurísticas populacionais (AG, PSO) são adequadas a
  busca global nesse cenário, sem exigir derivadas.

---

## 3. Formulação da otimização

| Elemento | Definição |
|---|---|
| **Variáveis de decisão** | 3 picos × 5 variáveis (15) + 22 pesos de regra (22) = **37 genes** |
| **Representação** | vetor real em [0,1]^37 (`src/evolutivo/codificacao.py`) |
| **Restrições / factibilidade** | reparo na decodificação garante `p0<p1<p2` dentro do universo → **partição fuzzy sempre válida**; pesos ∈ [0,1] |
| **Função objetivo (aptidão)** | **AUC** do sistema fuzzy sobre a base de treino — *o fuzzy é a função de fitness* |
| **Sentido** | **maximização** |
| **Métricas** | AUC (principal), acurácia/F1, melhor/média/desvio em 5 sementes, nº de avaliações, tempo, melhoria % |

> **Integração Fuzzy–Evolutiva (pontuação extra — Parte 2, Alt. 2):** cada cromossomo é decodificado em
> um sistema fuzzy Mamdani completo; o sistema pontua a base; a aptidão é a AUC dessas pontuações. Ou
> seja, **a solução fuzzy é a função de custo/avaliação da metaheurística.**

---

## 4. Motor evolutivo

### 4.1 Algoritmo Genético (`src/evolutivo/ag.py`)
- **Codificação:** real, [0,1]^37.
- **Seleção:** torneio (k = 3).
- **Cruzamento:** BLX-α (α = 0,5), adequado a codificação real.
- **Mutação:** gaussiana por gene (taxa 0,1; σ = 0,1) com **reflexão** nos limites.
- **Elitismo:** 2 melhores preservados por geração.
- **Inicialização:** população aleatória + **semeadura com o cromossomo expert** (e vizinhos) — garante
  que o resultado nunca seja pior que o especialista.
- **Parâmetros padrão:** população = 30, gerações = 30. **Parada:** nº máximo de gerações.

### 4.2 PSO (`src/evolutivo/pso.py`)
- **Partícula:** vetor em [0,1]^37. **Enxame:** 30 partículas, 30 iterações.
- **Atualização:** `v ← w·v + c1·r1·(pbest − x) + c2·r2·(gbest − x)`, `x ← clip(x+v, 0, 1)`.
- **Inércia:** w decai linearmente de 0,9 → 0,4; **c1 = c2 = 1,8**; **v_max = 0,2**.
- **Parada:** nº máximo de iterações. Mesmo orçamento de avaliações do AG (comparação justa).

### 4.3 Justificativa
AG e PSO são metaheurísticas populacionais consagradas para otimização global contínua sem derivadas.
São complementares: o AG explora por recombinação/mutação; o PSO por atração a melhores posições. Compará-los
(Parte 2, Alt. 3) evidencia robustez da solução e o custo/benefício de cada um.

---

## 5. Protótipo funcional

O protótipo é o **dashboard Streamlit** (`app/dashboard.py`), que integra as duas partes: o usuário
insere os dados do cliente, escolhe o modelo (expert ou otimizado), **executa a otimização (AG/PSO) ao
vivo**, visualiza a **curva de convergência** e o ganho de AUC, e aplica o modelo otimizado à avaliação.
Isso atende ao fluxo "inserir dados → executar otimização → visualizar solução" e configura **produto
avançado** (pontuação extra — Parte 2, Alt. 1).

---

## 6. Testes, validação e comparação

**Protocolo:** 5 execuções independentes (sementes 1–5) para cada método estocástico; treino com 700
amostras, teste com 300 (holdout). Orçamento ≈ 870–930 avaliações por execução. Scripts:
`python -m experimentos.exp_parte2_otimizacao`.

### 6.1 Resultados (AUC) — `experimentos/resultados/parte2_resumo.csv`

| Método | AUC treino (méd.±dp) | AUC teste (méd.±dp) | AUC teste (melhor) |
|---|---|---|---|
| **AG** | 0,799 ± 0,004 | **0,790 ± 0,015** | **0,813** |
| **PSO** | 0,799 ± 0,003 | **0,790 ± 0,011** | 0,801 |
| Busca Aleatória | 0,780 ± 0,001 | 0,776 ± 0,006 | 0,784 |
| Regressão Logística (alternativa simples) | — | 0,784 | 0,784 |
| Fuzzy Expert (sem otimização) | 0,768 | 0,760 | 0,760 |

- **Melhoria da melhor solução sobre o expert (teste): +6,9%.**
- **Comparação exigida pela lauda:** otimizado **vs sem otimização** (expert), **vs busca aleatória** e
  **vs método alternativo simples** (regressão logística) — todos presentes.

### 6.2 Evidência visual (`experimentos/resultados/`)
- `parte2_convergencia.png` — convergência (AUC treino × geração), média ± desvio em 5 sementes; AG e
  PSO convergem nitidamente acima da busca aleatória e do expert.
- `parte2_boxplot_teste.png` — distribuição da AUC de teste por método.
- `parte2_barras.png` — comparação das médias de AUC de teste (com baselines).
- `parte2_roc.png` — curva ROC (expert × melhor otimizado) no teste.

![Curva de convergência (AUC de treino por geração, média ± desvio em 5 sementes)](../experimentos/resultados/parte2_convergencia.png)
*Figura 1 — Convergência: AG e PSO sobem acima da busca aleatória e do expert.*

![Distribuição da AUC de teste por método](../experimentos/resultados/parte2_boxplot_teste.png)
*Figura 2 — Boxplot da AUC de teste nas 5 sementes.*

![Comparação das médias de AUC de teste](../experimentos/resultados/parte2_barras.png)
*Figura 3 — AUC de teste média por método (com baselines).*

![Curva ROC: fuzzy expert × melhor otimizado](../experimentos/resultados/parte2_roc.png)
*Figura 4 — Curva ROC no teste: o modelo otimizado domina o expert.*

### 6.3 Análise crítica
- **No objetivo (treino):** AG e PSO (0,799) superam claramente a busca aleatória (0,780) e o expert
  (0,768) — a busca guiada otimiza melhor a função de aptidão.
- **Na generalização (teste):** AG/PSO mantêm vantagem (0,790) sobre busca aleatória (0,776), logística
  (0,784) e expert (0,760). O fuzzy otimizado **supera a regressão logística**, confirmando que a
  estrutura não-linear (efeito em U + inversão de sinal) favorece o fuzzy.
- **AG × PSO:** desempenho médio equivalente; o AG atingiu o melhor pico (0,813) e o PSO teve **menor
  variância** no teste (0,011 vs 0,015) — mais estável.
- **Custo computacional:** ≈ 2 s por execução (≈ 900 avaliações), em CPU.

---

## 7. Limitações e riscos

- O espaço de busca (37-D) é **relativamente suave**; por isso a busca aleatória é um baseline
  competitivo. Em problemas maiores, a vantagem da busca guiada tende a crescer.
- Otimizar a AUC de treino pode causar **leve sobreajuste** (gap treino–teste ≈ 0,01 aqui, reduzido com
  mais dados). Mitigação futura: **aptidão por validação cruzada** dentro do treino.
- Resultados dependem de hiperparâmetros do AG/PSO; um estudo de sensibilidade ampliaria a análise.
- Dados sintéticos: a transferência para dados reais exige nova validação.

---

## 8. Conclusão e trabalhos futuros

A Computação Evolutiva ajustou automaticamente um sistema fuzzy interpretável, elevando sua AUC de teste
em até **+6,9%** sobre o ajuste manual e superando baselines lineares — **mantendo a explicabilidade**
da Parte 1. Trabalhos futuros: aptidão por validação cruzada, otimização também da topologia (nº de
termos/regras), algoritmos meméticos (AG + busca local) e estudo de sensibilidade dos hiperparâmetros.

## 9. Declaração de uso de IA
Ver `docs/declaracao_ia.md`.

## 10. Referências
1. Holland, J. H. (1975). *Adaptation in Natural and Artificial Systems*. University of Michigan Press.
2. Goldberg, D. E. (1989). *Genetic Algorithms in Search, Optimization, and Machine Learning*. Addison-Wesley.
3. Kennedy, J., & Eberhart, R. (1995). *Particle Swarm Optimization*. Proc. IEEE ICNN, 1942–1948.
4. Cordón, O., Herrera, F., Hoffmann, F., & Magdalena, L. (2001). *Genetic Fuzzy Systems*. World Scientific.
5. Ishibuchi, H., Nakashima, T., & Nii, M. (2004). *Classification and Modeling with Linguistic Information Granules*. Springer.
6. Zadeh, L. A. (1965). *Fuzzy sets*. Information and Control, 8(3), 338–353.
