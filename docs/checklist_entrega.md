# Checklist de Entrega — mapeamento dos requisitos das laudas

Marque ✅ após conferir cada item no repositório. "Onde" aponta o arquivo/evidência.

## Comum às duas partes
- [ ] Equipe, turma e modalidade identificadas — **onde:** `README.md`, capa dos relatórios
- [ ] Repositório GitHub acessível com README completo — **onde:** `README.md`
- [ ] Código-fonte organizado e executável — **onde:** `src/`, `app/`, `experimentos/`
- [ ] Instruções de instalação/execução e dependências — **onde:** `README.md`, `requirements.txt`
- [ ] Testes automatizados (reprodutíveis) — **onde:** `tests/` (`pytest -v`, 22 testes)
- [ ] Declaração de uso de IA — **onde:** `docs/declaracao_ia.md`
- [ ] Slides — **onde:** `docs/slides_outline.md` (converter em PDF/apresentação)
- [ ] Coerência entre PDF, código, GitHub e demonstração

## Parte 1 — Sistema de Controle Fuzzy (Opção B, Mamdani)
- [ ] Problema realista e público-alvo — **onde:** `docs/parte1_relatorio.md` §2
- [ ] ≥2 entradas e 1 saída → **4 entradas + 1 saída** — **onde:** `src/sistema_credito.py`
- [ ] ≥3 termos linguísticos (entrada principal e saída) → **3 por variável** — **onde:** idem
- [ ] Funções de pertinência (gráficos/parâmetros) — **onde:** `parte1_pertinencias.png`, relatório §4.2
- [ ] ≥12 regras → **22 regras** — **onde:** `parte1_base_regras.csv`, relatório §4.3
- [ ] Inferência/defuzzificação explicadas — **onde:** relatório §4.4; `src/fuzzy/motor.py`
- [ ] ≥6 cenários de teste (baixo/médio/alto/fronteiriço/conflitante/crítico) → **7** — **onde:** `parte1_cenarios_teste.csv`
- [ ] Validação (superfícies de controle, tabelas) — **onde:** `parte1_superficies_controle.png`
- [ ] Comparação com método simples — **onde:** `parte1_comparacao_metodo_simples.csv` (Fuzzy 0,761 > manual 0,740)
- [ ] Reprodução e consistência — **onde:** `experimentos/exp_parte1_fuzzy.py`
- [ ] **Extra (0,5):** otimização de parâmetros fuzzy com AG/PSO — **onde:** Parte 2 (integrada)

## Parte 2 — IA Evolutiva (Protótipo com AG e PSO)
- [ ] Problema formulado como otimização — **onde:** `docs/parte2_relatorio.md` §3
- [ ] Representação da solução (cromossomo 37 genes) — **onde:** `src/evolutivo/codificacao.py`
- [ ] Restrições / soluções factíveis (reparo da partição) — **onde:** idem; relatório §3
- [ ] Função de aptidão (AUC = fuzzy como fitness) — **onde:** `src/evolutivo/aptidao.py`
- [ ] Operadores, parâmetros e critério de parada (AG e PSO) — **onde:** `ag.py`, `pso.py`; relatório §4
- [ ] Protótipo funcional (inserir dados → otimizar → visualizar) — **onde:** `app/dashboard.py`
- [ ] ≥5 execuções independentes com sementes distintas — **onde:** `exp_parte2_otimizacao.py` (sementes 1–5)
- [ ] Comparação com sem-otimização / busca aleatória / método alternativo — **onde:** `parte2_resumo.csv`
- [ ] Métrica principal (AUC) + comparação + evidência visual — **onde:** `parte2_*.png`, `parte2_resumo.csv`
- [ ] Explicação dos parâmetros e análise de limitações — **onde:** relatório §4, §7
- [ ] **Extra (0,5):** integração Fuzzy–Evolutiva (Alt. 2) e/ou produto avançado (Alt. 1, dashboard)

## Métricas apresentadas (exigência mínima da lauda)
- [ ] Métrica principal ligada à aptidão: **AUC** (treino e teste)
- [ ] Métrica de comparação com baseline: vs expert, busca aleatória e regressão logística
- [ ] Evidência visual: curva de convergência, boxplot, barras, ROC, superfícies
- [ ] Parâmetros do algoritmo explicados (relatório §4)
- [ ] Análise de limitações e interpretação crítica (relatório §7)
