# Roteiro de Slides — Apresentação (5 a 15 min)

Sistema Fuzzy-Evolutivo para Avaliação de Risco de Crédito (Partes 1 e 2).
Todos os integrantes devem apresentar e dominar a parte que falam. Sugestão: ~12 slides.

> Dica: os slides apoiam a **demonstração ao vivo** (dashboard) — não a substituem.

---

**Slide 1 — Capa**
Título, disciplina, turma, equipe (3), link do GitHub. Uma frase: *"Decisão de crédito explicável com
fuzzy, calibrada automaticamente por algoritmos evolutivos."*

**Slide 2 — Problema e usuário-alvo** *(Integrante A)*
- Conceder crédito = decidir sob incerteza, com fatores graduais/linguísticos.
- Usuário: analista/mesa de risco. Decisão: Aprovar / Revisar / Negar.
- Por que fuzzy: interpretável/auditável + risco **não-linear**.

**Slide 3 — Visão geral da solução (integração das 2 partes)**
- Diagrama: Entradas → **Motor Fuzzy (Parte 1)** → risco → decisão; **AG/PSO (Parte 2)** otimiza o fuzzy;
  aptidão = desempenho do fuzzy.

**Slide 4 — Modelagem fuzzy** *(Integrante A)*
- 4 entradas + 1 saída, 3 termos cada; partições triangulares (mostrar `parte1_pertinencias.png`).
- 22 regras; destacar regras de **interação** e **inversão de sinal**.

**Slide 5 — Inferência Mamdani**
- Fuzzificação → ativação (min) → implicação → agregação (max) → defuzzificação (centroide).
- Mostrar o gráfico de defuzzificação do dashboard para um cliente.

**Slide 6 — Por que fuzzy? (estrutura não-linear)** *(Integrante B)*
- Efeito em U (thin-file + sobre-endividamento) e inversão de sinal (exposição × score).
- Superfícies de controle (`parte1_superficies_controle.png`).

**Slide 7 — Resultados Parte 1**
- 7 cenários de teste (tabela); destaque "bom score + alta exposição → APROVAR".
- Comparação com método simples: **Fuzzy 0,761 > manual 0,740 (AUC)**.

**Slide 8 — Otimização evolutiva: formulação** *(Integrante C)*
- Cromossomo (35 genes): picos das pertinências + pesos de regra; restrições por reparo.
- **Aptidão = AUC do fuzzy** (integração Fuzzy–Evolutiva). Maximização.

**Slide 9 — AG e PSO**
- AG: torneio, BLX-α, mutação gaussiana, elitismo.
- PSO: inércia decrescente, c1/c2, v_max.
- Mesmo orçamento → comparação justa.

**Slide 10 — Resultados Parte 2** *(Integrante C)*
- Tabela: AG/PSO 0,790 > Aleatória 0,776 > Logística 0,784? (logística 0,784) > Expert 0,760.
- Melhor otimizado **0,813 (+6,9% sobre o expert)**.
- Mostrar `parte2_convergencia.png` e `parte2_boxplot_teste.png`.

**Slide 11 — Demonstração ao vivo** *(todos)*
- Dashboard: avaliar um cliente → explicação das regras → rodar AG/PSO → ver convergência e ganho →
  aplicar modelo otimizado → avaliação em lote.

**Slide 12 — Discussão, limitações e conclusão** *(Integrante B)*
- Fuzzy otimizado supera baselines lineares **mantendo explicabilidade**.
- Limitações: dados sintéticos; leve sobreajuste; landscape suave; hiperparâmetros.
- Futuro: aptidão por validação cruzada, TSK, estudo de sensibilidade, dados reais.
- Encerrar com a frase da capa + uso responsável de IA (declaração).

---

### Checklist de defesa (perguntas prováveis)
- Por que centroide na defuzzificação? Por que t-norma mínimo?
- O que cada gene representa? Como o reparo garante partição válida?
- Por que AUC como aptidão (e não acurácia)?
- AG vs PSO: quando preferir cada um?
- Por que a regressão logística perde para o fuzzy otimizado aqui?
