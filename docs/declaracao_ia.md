# Declaração de Uso de Inteligência Artificial

**Projeto:** Sistema Fuzzy-Evolutivo para Avaliação de Risco de Crédito (Partes 1 e 2)
**Disciplina:** Inteligência Artificial e Computacional (0700M8) — CESUPA — 2026.1
**Equipe (3 integrantes):** *Nome 1*, *Nome 2*, *Nome 3*

A equipe declara, com transparência, o uso de ferramentas de IA generativa no desenvolvimento deste
trabalho, conforme exigido pela atividade. **Todo o material entregue foi revisado criticamente,
executado e validado pela equipe**, que assume integral responsabilidade pelo conteúdo final.

## Ferramentas e finalidades

| Ferramenta | Finalidade | Prompt/comando resumido | Revisão crítica da equipe |
|---|---|---|---|
| **Claude (Anthropic)** — assistente de programação (via Claude Code) | Estruturar o projeto, gerar esboço do motor fuzzy e dos algoritmos AG/PSO, escrever scripts de experimento, dashboard, testes e rascunho da documentação | "Implementar motor Mamdani vetorizado", "AG e PSO de codificação real para otimizar parâmetros fuzzy maximizando AUC", "gerar dados sintéticos não-lineares para risco de crédito", "criar dashboard Streamlit", "escrever testes pytest" | Lemos e entendemos cada módulo; **executamos** todos os scripts e testes; **ajustamos** o modelo-verdade dos dados para refletir o domínio (efeito em U e inversão de sinal); validamos os números reportados contra as saídas reais; corrigimos avisos de depreciação. |

## O que foi aceito, ajustado e validado

- **Aceito:** a arquitetura modular (`fuzzy/`, `evolutivo/`), a parametrização das partições por "picos"
  e a estrutura dos relatórios.
- **Ajustado:** a base de regras e o modelo gerador de dados, para que a lógica fuzzy fosse de fato
  adequada ao problema (e não apenas exigida); hiperparâmetros de AG/PSO; faixas de decisão.
- **Validado:** todos os resultados deste documento e dos relatórios foram **reproduzidos executando o
  código** (`pytest`, `exp_parte1_fuzzy`, `exp_parte2_otimizacao`). As 22 regras, as métricas (AUC,
  acurácia, F1) e os gráficos correspondem ao que está implementado no repositório.

## Responsabilidade

A equipe compreende os conceitos de lógica fuzzy (fuzzificação, inferência Mamdani, defuzzificação) e de
Computação Evolutiva (representação, aptidão, operadores, convergência) empregados, e está apta a
explicar e defender tecnicamente cada decisão de projeto e implementação. O uso de IA serviu como apoio
à produtividade, **não como substituto da compreensão ou da revisão humana**.

> *Observação para a equipe:* ajustem os nomes, a turma e detalhem na coluna "Prompt/comando resumido"
> os usos reais de cada integrante antes da entrega.
