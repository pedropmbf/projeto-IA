# PARTE 1 — Sistema de Controle Fuzzy para Avaliação de Risco de Crédito

**Disciplina:** Inteligência Artificial e Computacional (0700M8) · CESUPA · Prof. Daniel Leal Souza · 2026.1
**Modalidade:** Opção B — Aplicação / Produto · **Modelo de inferência:** Mamdani
**Turma:** CC5MA / CC5NA *(preencher)*
**Equipe (3 integrantes):** *Pedro Paulo Bezerra — 24070313*, *Yuri Monteiro Alencar Aguiar — 24070309*, *João Vitor Rath de Souza Franco — 24070338*
**Repositório GitHub:** *https://github.com/pedropmbf/projeto-IA*

> PDF técnico da Parte 1. As figuras estão embutidas; os artefatos correspondentes ficam em `experimentos/resultados/`.

---

## 1. Resumo

Apresentamos um **sistema especialista fuzzy (Mamdani)** que avalia o **risco de inadimplência** de
um solicitante de crédito a partir de quatro variáveis financeiras e o converte em uma **decisão de
crédito** (Aprovar / Revisar / Negar). O sistema foi concebido como produto de **apoio à decisão**
para analistas de crédito de cooperativas e fintechs. A lógica fuzzy foi escolhida porque o domínio é
permeado de **gradação e imprecisão linguística** ("renda muito comprometida", "bom histórico",
"cliente novo") e porque o risco real apresenta **efeitos não-lineares e de interação** que regras
fuzzy capturam naturalmente. No conjunto de teste, o sistema fuzzy obteve **AUC = 0,761**, superando um
**método simples** (score linear ponderado, AUC = 0,740). A Parte 2 estende este trabalho otimizando
automaticamente os parâmetros do sistema com Algoritmos Genéticos e PSO.

---

## 2. Introdução, problema e justificativa

### 2.1 Problema e público-alvo
A concessão de crédito exige decidir, sob incerteza, se um cliente honrará o pagamento. Analistas
combinam mentalmente fatores como nível de endividamento, histórico, estabilidade e exposição — um
raciocínio **qualitativo e gradual**, difícil de reduzir a um corte rígido (`score > X`).

- **Usuário-alvo:** analista de crédito / mesa de risco de cooperativas, fintechs e financeiras.
- **Decisão apoiada:** aprovar, encaminhar para revisão manual, ou negar a solicitação.
- **Por que fuzzy:** (i) as variáveis são naturalmente linguísticas e graduais; (ii) o sistema é
  **interpretável e auditável** — cada decisão é explicada por regras em linguagem natural, requisito
  essencial em crédito (justificativa de recusa, *fair lending*); (iii) o risco é **não-linear**
  (ver §5), o que penaliza modelos lineares.

### 2.2 Requisitos
**Funcionais**
- RF1: receber 4 variáveis de entrada do cliente e produzir um risco contínuo (0–100).
- RF2: traduzir o risco em decisão (APROVAR/REVISAR/NEGAR) por faixas.
- RF3: explicar a decisão (regras acionadas e pertinências).
- RF4: avaliar uma base de clientes em lote e reportar métricas.
- RF5: permitir inspecionar funções de pertinência, base de regras e superfícies de controle.

**Não funcionais**
- RNF1: execução reprodutível (sementes fixas) e leve (sem GPU).
- RNF2: motor fuzzy próprio (transparência didática), sem biblioteca-caixa-preta.
- RNF3: interface clara (dashboard) e documentação que permita reprodução por terceiros.

**Entradas / Saída / Fluxo de uso**

| Item | Descrição |
|---|---|
| Entradas | `comprometimento` (% renda), `score` (0–100), `estabilidade` (anos), `valor_garantia` (% valor/garantia) |
| Saída | `risco` de inadimplência (0–100) → decisão (APROVAR/REVISAR/NEGAR) |
| Fluxo | usuário informa os dados → fuzzificação → inferência Mamdani → defuzzificação → decisão + explicação |

**Limitações e riscos de interpretação incorreta**
- O risco é uma **recomendação de apoio**, não uma decisão automática final.
- Parâmetros calibrados para a base de exemplo; em produção exigem recalibração com dados reais.
- Risco de interpretar o score como probabilidade exata — ele é um **grau relativo** de risco.

---

## 3. Fundamentação teórica

Lógica fuzzy (Zadeh, 1965) generaliza a teoria de conjuntos clássica permitindo **pertinência parcial**
∈ [0,1]. Um **sistema de inferência Mamdani** (Mamdani & Assilian, 1975) opera em quatro etapas:
**fuzzificação** (grau de pertinência das entradas nos termos linguísticos), **inferência** (avaliação
das regras SE–ENTÃO via t-norma/s-norma), **agregação** dos consequentes e **defuzzificação** (obtenção
de um valor crisp, aqui pelo **centroide**). A escolha de variáveis linguísticas, universos de discurso,
funções de pertinência e base de regras codifica o conhecimento do domínio.

---

## 4. Modelagem fuzzy

### 4.1 Variáveis e universos de discurso

| Variável | Papel | Universo | Unidade | Termos |
|---|---|---|---|---|
| `comprometimento` | entrada | [0, 100] | % da renda | Baixo, Medio, Alto |
| `score` | entrada | [0, 100] | pontos | Ruim, Regular, Bom |
| `estabilidade` | entrada | [0, 20] | anos | Curta, Media, Longa |
| `valor_garantia` | entrada | [0, 150] | % valor/garantia | Baixo, Medio, Alto |
| `risco` | saída | [0, 100] | índice | Baixo, Medio, Alto |

São **4 entradas e 1 saída** (acima do mínimo de 2 entradas; soluções com ≥3 entradas são valorizadas),
com **3 termos linguísticos** em cada variável (≥3 na entrada principal e ≥3 na saída, como exige o modelo Mamdani).

### 4.2 Funções de pertinência

Cada variável usa **3 funções triangulares** definidas por 3 picos `p0 < p1 < p2` (ver
`src/sistema_credito.py`), formando uma **partição com cobertura total e sobreposição**:
- termo baixo = triangular(lo, lo, p1) — ombro à esquerda;
- termo médio = triangular(p0, p1, p2);
- termo alto = triangular(p1, hi, hi) — ombro à direita.

Picos do sistema especialista: `comprometimento` (30/50/70), `score` (35/55/75),
`estabilidade` (4/8/12), `valor_garantia` (45/75/105), `risco` (30/50/70). As funções estão
visualizadas em **`experimentos/resultados/parte1_pertinencias.png`** (gerada pelo script da Parte 1).
A justificativa da forma: triangular é simples, interpretável e suficiente; a largura garante que
nenhuma função seja estreita demais (perdendo o caráter fuzzy) nem larga a ponto de tornar o sistema
indiferente.

![Funções de pertinência das 4 entradas e da saída (sistema expert)](../experimentos/resultados/parte1_pertinencias.png)
*Figura 1 — Funções de pertinência (3 termos triangulares por variável).*

### 4.3 Base de regras (22 regras)

A base tem **22 regras** SE–ENTÃO (acima do mínimo de 12), derivadas de conhecimento de domínio sobre
risco de crédito. A tabela completa está em **`experimentos/resultados/parte1_base_regras.csv`**.
Exemplos representativos:

- SE `score` é Bom E `comprometimento` é Baixo ENTÃO `risco` é Baixo
- SE `score` é Ruim E `comprometimento` é Alto ENTÃO `risco` é Alto
- SE `estabilidade` é Curta E `comprometimento` é Alto ENTÃO `risco` é Alto
- SE `valor_garantia` é Alto E `score` é Ruim ENTÃO `risco` é Alto **(exposição perigosa só com score ruim)**
- SE `valor_garantia` é Alto E `score` é Bom ENTÃO `risco` é Baixo **(boa exposição é tolerada — inversão de sinal)**
- SE `comprometimento` é Baixo E `estabilidade` é Curta ENTÃO `risco` é Medio **(efeito *thin-file*)**

As três últimas codificam **interações** e o **efeito em U** que justificam o uso de fuzzy (§5/§6).

### 4.4 Inferência e defuzzificação (Mamdani)

- **Operador E (t-norma):** mínimo (padrão); o produto também é suportado.
- **Implicação:** recorte (mínimo) da função de saída pela força de ativação da regra.
- **Agregação (s-norma):** máximo sobre todas as regras.
- **Defuzzificação:** centroide (centro de gravidade) sobre o universo de saída discretizado.
- **Peso de regra:** cada regra possui peso ∈ [0,1] (todos = 1 no expert; otimizados na Parte 2).

O motor está implementado em `src/fuzzy/motor.py`, em versão vetorizada (avalia uma base inteira de uma
vez), o que viabiliza a otimização da Parte 2.

---

## 5. Por que fuzzy? (estrutura não-linear do risco)

Para demonstrar a adequação da lógica fuzzy, o conjunto de dados de exemplo é gerado por um
**modelo-verdade não-linear** (`data/gerar_dados.py`) com dois fenômenos realistas:

1. **Efeito em U na renda comprometida:** o risco é **mínimo no uso moderado** (~35%) e cresce nos dois
   extremos — sobre-endividamento (alto) e *thin-file*/ausência de histórico (muito baixo). Um modelo
   **linear** só consegue uma reta monótona e erra os dois extremos.
2. **Inversão de sinal (interação):** alta exposição (`valor_garantia`) só é perigosa quando o `score`
   é ruim; para bom pagador, é quase inofensiva. O efeito de uma variável **muda de sinal** conforme
   outra — algo que um modelo aditivo não representa.

Regras fuzzy com 3 termos + AND de antecedentes capturam ambos os padrões.

---

## 6. Implementação e arquitetura

- **Linguagem:** Python 3.10+. **Bibliotecas:** numpy, pandas, matplotlib (gráficos), streamlit (produto).
- **Motor fuzzy próprio** (`src/fuzzy/`): `pertinencia.py`, `variaveis.py`, `regras.py`, `motor.py`.
- **Sistema de crédito** (`src/sistema_credito.py`): variáveis, partições, 22 regras, faixas de decisão.
- **Produto:** dashboard Streamlit (`app/dashboard.py`) — entrada de dados, decisão, explicação,
  superfícies, base de regras e avaliação em lote.
- **Execução:** ver README. `streamlit run app/dashboard.py`; experimentos via
  `python -m experimentos.exp_parte1_fuzzy`.
- **Estrutura do GitHub:** descrita no README (código, dados, resultados, testes, docs, slides).

---

## 7. Experimentos, resultados e análise

### 7.1 Cenários de teste (7 casos)
Arquivo: `experimentos/resultados/parte1_cenarios_teste.csv`.

| Cenário | risco | decisão |
|---|---|---|
| Excelente pagador | 17,1 | APROVAR |
| Péssimo perfil | 82,8 | NEGAR |
| Cliente médio | 48,0 | REVISAR |
| Fronteiriço (limiar) | 60,3 | REVISAR |
| Conflitante (score ótimo + renda comprometida) | 51,8 | REVISAR |
| Crítico (instável + exposto + score ruim) | 81,1 | NEGAR |
| Bom score, alta exposição | 28,3 | APROVAR |

Cobrem casos baixos, médios, altos, **fronteiriços**, **conflitantes** e **críticos**. Destaque: o caso
*"Bom score, alta exposição → APROVAR (28,3)"* evidencia a **inversão de sinal** capturada pelas regras.

### 7.2 Evidência visual
- **Funções de pertinência:** `parte1_pertinencias.png` (Figura 1, §4.2).
- **Superfícies de controle:** `parte1_superficies_controle.png` (risco × comprometimento×score e
  risco × estabilidade×valor_garantia), evidenciando o comportamento não-linear.

![Superfícies de controle do sistema fuzzy](../experimentos/resultados/parte1_superficies_controle.png)
*Figura 2 — Superfícies de controle: o risco varia de forma não-linear com as entradas.*

### 7.3 Comparação com método simples (no conjunto de teste)
Arquivo: `experimentos/resultados/parte1_comparacao_metodo_simples.csv`.

| Método | AUC | Acurácia | F1 |
|---|---|---|---|
| **Fuzzy Mamdani (expert)** | **0,761** | 0,713 | 0,561 |
| Score manual (linear ponderado) | 0,740 | 0,710 | 0,558 |

O fuzzy supera o método simples, pois o score linear não modela o efeito em U nem a inversão de sinal.
A **métrica principal é a AUC** (capacidade de ordenar corretamente o risco, independente do limiar);
reportamos também acurácia/F1 no limiar de decisão (risco ≥ 50).

---

## 8. Limitações e trabalhos futuros

- Dados **sintéticos** (controlados e reprodutíveis); em produção, recalibrar com dados reais.
- Parâmetros do especialista são bons, mas **subótimos** — endereçado na Parte 2 (otimização AG/PSO).
- Funções triangulares; gaussianas/trapezoidais poderiam suavizar superfícies.
- Trabalhos futuros: integração TSK, regras extraídas de dados, validação com especialista humano.

A otimização automática dos parâmetros (pontuação extra da Parte 1, via AG/PSO) está implementada e
documentada na **Parte 2**.

---

## 9. Declaração de uso de IA
Ver `docs/declaracao_ia.md`.

## 10. Referências
1. Zadeh, L. A. (1965). *Fuzzy sets*. Information and Control, 8(3), 338–353.
2. Mamdani, E. H., & Assilian, S. (1975). *An experiment in linguistic synthesis with a fuzzy logic controller*. Int. J. Man-Machine Studies, 7(1), 1–13.
3. Ross, T. J. (2010). *Fuzzy Logic with Engineering Applications* (3rd ed.). Wiley.
4. Cordón, O., Herrera, F., Hoffmann, F., & Magdalena, L. (2001). *Genetic Fuzzy Systems*. World Scientific.
