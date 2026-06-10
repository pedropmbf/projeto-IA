# 🎬 Roteiro de Demonstração ao Vivo (terminal + dashboard)

> Para a apresentação: a sequência exata de comandos a rodar no terminal, **o que o professor vê** e a
> **saída real** de cada um (capturada da execução). Tudo é reprodutível — serve também como *evidência de
> execução / logs* exigida pelas laudas.
>
> **Antes de começar:** abrir o terminal na raiz do projeto (`projeto-IA/`) com o ambiente Python pronto
> (`pip install -r requirements.txt`). Deixar o dashboard já aberto numa aba do navegador ajuda na transição.

---

## Ordem recomendada da demo (≈ 4–6 min)

| Passo | Comando | Mostra |
|---|---|---|
| 1 | `python -m experimentos.exp_formas_pertinencia` | As 3 formas de pertinência (tri/trap/gauss) + valores |
| 2 | `python -m experimentos.exp_parte1_fuzzy` | Parte 1: regras, cenários, superfícies, comparação |
| 3 | `python -m experimentos.demo_ao_vivo` | **AG e PSO otimizando ao vivo** (AUC subindo) |
| 4 | `streamlit run app/dashboard.py` | Produto interativo (avaliar cliente + otimizar) |
| 5 *(opcional)* | `python -m experimentos.exp_parte2_otimizacao` | Experimento completo (5 sementes + gráficos) |
| 6 *(opcional)* | `pytest -v` | 22 testes automatizados passando |

---

## Passo 1 — Formas de função de pertinência
**Comando:**
```bash
python -m experimentos.exp_formas_pertinencia
```
**Narração:** *"O motor fuzzy suporta três formas de pertinência. O sistema de crédito usa a triangular pela
interpretabilidade, mas a trapezoidal e a gaussiana estão implementadas e testadas — aqui estão as três lado
a lado."* (abrir a figura `experimentos/resultados/formas_pertinencia.png`)

**Saída real:**
```
DEMO - Formas de funcao de pertinencia (triangular / trapezoidal / gaussiana)
Grau de pertinencia em pontos de exemplo (variavel: score):

  Triangular
    score =  20  ->  {'Ruim': 0.6, 'Regular': 0.0, 'Bom': 0.0}
    score =  50  ->  {'Ruim': 0.0, 'Regular': 1.0, 'Bom': 0.0}
    score =  80  ->  {'Ruim': 0.0, 'Regular': 0.0, 'Bom': 0.6}
  Trapezoidal
    score =  20  ->  {'Ruim': 1.0, 'Regular': 0.0, 'Bom': 0.0}
    ...
  Gaussiana
    score =  20  ->  {'Ruim': 0.857, 'Regular': 0.135, 'Bom': 0.001}
    ...
Figura comparativa salva em: experimentos/resultados/formas_pertinencia.png
```
> 💡 Note a diferença nas **bordas**: a triangular faz "ombro" (grau 1 no canto), a gaussiana tem **cauda**
> (no score=20 ainda dá 0,135 em "Regular"). Bom ponto para defender a escolha da triangular.

---

## Passo 2 — Parte 1: sistema fuzzy expert
**Comando:**
```bash
python -m experimentos.exp_parte1_fuzzy
```
**Narração:** *"Aqui o sistema fuzzy roda nos 7 cenários de teste e é comparado com um método linear simples.
Repare que ele já vence sem nenhuma otimização."*

**Saída real:**
```
[1] Base de regras (22 regras) -> .../parte1_base_regras.csv
[2] Funcoes de pertinencia -> .../parte1_pertinencias.png
[3] 7 cenarios de teste -> .../parte1_cenarios_teste.csv
                                      cenario  risco decisao
                    Excelente pagador (baixo)   17.1 APROVAR
                        Pessimo perfil (alto)   82.8   NEGAR
                                Cliente medio   48.0 REVISAR
              Fronteirico (limiar de decisao)   60.3 REVISAR
Conflitante (score otimo, renda comprometida)   51.8 REVISAR
    Critico (instavel + exposto + score ruim)   81.1   NEGAR
                    Bom score, alta exposicao   28.3 APROVAR
[4] Superficies de controle -> .../parte1_superficies_controle.png

[5] Comparacao no conjunto de TESTE (limiar=50):
     Fuzzy Mamdani (expert) | AUC=0.761 | acc=0.713 | F1=0.561 | prec=0.604 | rev=0.524
      Score manual (linear) | AUC=0.740 | acc=0.710 | F1=0.558 | prec=0.598 | rev=0.524
```
> 💡 Destaque o cenário *"Bom score, alta exposição → risco 28,3 → APROVAR"*: é a **inversão de sinal**
> funcionando. E *"score ótimo + renda comprometida → 51,8 → REVISAR"*: o sistema trata o **conflito**.

---

## Passo 3 — Otimização evolutiva AO VIVO (o ponto alto)
**Comando:**
```bash
python -m experimentos.demo_ao_vivo
```
**Narração:** *"Agora o algoritmo genético e o PSO ajustam o sistema fuzzy sozinhos. Acompanhem a AUC subindo
a cada geração — eles partem do sistema expert e melhoram a partir dele."*

**Saída real (trechos — no terminal isso rola ao vivo, linha a linha):**
```
[1] Carregando dados rotulados (reprodutiveis por seed)...
    treino = 700 amostras | teste = 300 amostras
    inadimplencia: treino = 39.6% | teste = 35.0%

[2] Sistema fuzzy EXPERT (sem otimizacao) -- ponto de partida:
    AUC treino = 0.7684 | AUC teste = 0.7603
----------------------------------------------------------------------
[3] ALGORITMO GENETICO  (seed=1, pop=20, geracoes=20)
  [AG]  geracao 01/20 | melhor AUC=0.7746 | media=0.7277
  [AG]  geracao 05/20 | melhor AUC=0.7811 | media=0.7691
  [AG]  geracao 10/20 | melhor AUC=0.7883 | media=0.7722
  [AG]  geracao 15/20 | melhor AUC=0.7912 | media=0.7869
  [AG]  geracao 20/20 | melhor AUC=0.7943 | media=0.7863
    => AG: AUC treino=0.7943 | teste=0.7748 | 380 avaliacoes | 0.4s
----------------------------------------------------------------------
[4] PSO  (seed=1, particulas=20, iteracoes=20)
  [PSO] iteracao 01/20 | melhor AUC=0.7684 | media=0.7411
  [PSO] iteracao 10/20 | melhor AUC=0.7863 | media=0.7717
  [PSO] iteracao 20/20 | melhor AUC=0.7931 | media=0.7879
    => PSO: AUC treino=0.7931 | teste=0.7847 | 420 avaliacoes | 0.4s
----------------------------------------------------------------------
[5] RESUMO -- AUC no conjunto de TESTE:
    Fuzzy Expert (sem otim.) : 0.7603
    AG  (otimizado)          : 0.7748  (+1.9% vs expert)
    PSO (otimizado)          : 0.7847  (+3.2% vs expert)
```
> ⚠️ **Importante (para não se confundir na defesa):** esta demo é **rápida** (1 semente, pop=20, 20
> gerações) → ganho menor. Os **números oficiais** vêm do experimento completo (5 sementes, pop=30, 30
> gerações): **melhor AUC 0,8125 = +6,9%** sobre o expert. Se o professor quiser, rode o Passo 5.

---

## Passo 4 — Dashboard (produto interativo)
**Comando:**
```bash
streamlit run app/dashboard.py
```
**Narração / roteiro de cliques:**
1. Aba **"Avaliação do cliente"**: mexer nos sliders → mostrar risco, decisão (🟢/🟡/🔴), o gráfico de
   **defuzzificação** e as **regras acionadas**.
2. Aba **"Otimização evolutiva"**: escolher AG ou PSO → clicar **"Otimizar agora"** → ver a **curva de
   convergência** e o ganho de AUC ao vivo.
3. Voltar à aba 1, selecionar **"Fuzzy Otimizado (sessão atual)"** → mostrar a decisão com o modelo melhorado.
4. Aba **"Avaliação em lote"**: AUC, F1 e **matriz de confusão** na base de teste.

> 💡 Frase de transição: *"o dashboard usa exatamente o mesmo código que acabamos de ver no terminal — não é
> uma maquete."*

---

## Passo 5 *(opcional)* — Experimento completo (números oficiais)
**Comando:**
```bash
python -m experimentos.exp_parte2_otimizacao
```
Roda AG × PSO × busca aleatória em **5 sementes**, imprime o resumo e **regenera os gráficos**
(`parte2_convergencia.png`, `parte2_boxplot_teste.png`, `parte2_barras.png`, `parte2_roc.png`) e os CSVs.
Demora alguns segundos. Use se o professor pedir os resultados oficiais reproduzidos na hora.

---

## Passo 6 *(opcional)* — Testes automatizados
**Comando:**
```bash
pytest -v
```
**Mostra:** **22 testes passando** (motor fuzzy, métricas, codificação, reprodutibilidade do AG/PSO).
Bom para responder *"como vocês garantem que está correto?"*.

---

## Dicas finais
- **Reprodutibilidade:** todos os comandos usam sementes fixas → a mesma saída se repete. Pode dizer isso.
- **Se algo travar:** os experimentos geram os arquivos em `experimentos/resultados/` — abra os PNGs/CSVs já
  prontos como plano B.
- **Tamanho de fonte do terminal:** aumente antes de apresentar para a plateia enxergar a AUC subindo.
