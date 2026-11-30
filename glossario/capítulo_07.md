# Glossário Técnico — Capítulo 7

> *Fine-tuning to Follow Instructions*

Glossário elaborado a partir da leitura do Capítulo 7 do livro **Build a Large Language Model (From Scratch)**, de Sebastian Raschka. Ele cobre:

- o ajuste fino **supervisionado** para seguir instruções;
- a estrutura de um **conjunto de instruções** (instrução, entrada e resposta) e o formato **Alpaca**;
- a montagem dos **lotes** com padding dinâmico e o índice ignorado `-100`;
- a **avaliação das respostas**, com métricas de sobreposição e com um LLM avaliador.

Seguindo o enunciado da Sprint 6, cada termo apresenta sua definição, sua **função no fine-tuning** e sua relação com os demais componentes do modelo.

| | |
|---|---|
| **Integrantes** | Pedro Devens Dellalibera e João Gabriel Trevisol |
| **Disciplina** | Inteligência Artificial e Sistemas Inteligentes |

---

## Sumário

1. [Fine-Tuning de Instruções (Instruction Fine-Tuning)](#1-fine-tuning-de-instruções-instruction-fine-tuning)
2. [Ajuste Fino Supervisionado (Supervised Fine-Tuning)](#2-ajuste-fino-supervisionado-supervised-fine-tuning)
3. [Conjunto de Instruções (Instruction Dataset)](#3-conjunto-de-instruções-instruction-dataset)
4. [Modelo de Prompt Alpaca (Alpaca Prompt Template)](#4-modelo-de-prompt-alpaca-alpaca-prompt-template)
5. [Função de Agrupamento Personalizada (Custom Collate Function)](#5-função-de-agrupamento-personalizada-custom-collate-function)
6. [Preenchimento Dinâmico (Dynamic Padding)](#6-preenchimento-dinâmico-dynamic-padding)
7. [Índice Ignorado (Ignore Index)](#7-índice-ignorado-ignore-index)
8. [Token de Parada (End-of-Text Token)](#8-token-de-parada-end-of-text-token)
9. [Extração da Resposta (Response Extraction)](#9-extração-da-resposta-response-extraction)
10. [Avaliação das Respostas (Response Evaluation)](#10-avaliação-das-respostas-response-evaluation)
11. [LLM como Avaliador (LLM-as-a-Judge)](#11-llm-como-avaliador-llm-as-a-judge)
12. [Métricas de Sobreposição (Overlap Metrics)](#12-métricas-de-sobreposição-overlap-metrics)
13. [Máscara das Instruções (Instruction Masking)](#13-máscara-das-instruções-instruction-masking)
14. [Esquecimento Catastrófico (Catastrophic Forgetting)](#14-esquecimento-catastrófico-catastrophic-forgetting)

---

## 1. Fine-Tuning de Instruções (Instruction Fine-Tuning)

**Tradução:** Ajuste fino por instruções

**Definição:** Ajuste de um modelo pré-treinado com pares de instrução e resposta, para que ele passe a responder pedidos escritos em linguagem natural.

**Função no fine-tuning:** É a tarefa do Capítulo 7. Aproxima o comportamento do GPT-2, que só continua textos, daquele esperado de um assistente conversacional.

**Relação com outros conceitos:** É um tipo de [Supervised Fine-Tuning](#2-ajuste-fino-supervisionado-supervised-fine-tuning) e usa um [Instruction Dataset](#3-conjunto-de-instruções-instruction-dataset). Ao contrário da classificação (Capítulo 6), mantém a camada de saída de 50.257 tokens e continua gerando texto.

**Exemplo:** Antes do ajuste, o GPT-2 recebe "Convert the active sentence to passive" e só repete o enunciado. Depois, responde com a frase na voz passiva.

---

## 2. Ajuste Fino Supervisionado (Supervised Fine-Tuning)

**Tradução:** Ajuste fino supervisionado (SFT)

**Definição:** Ajuste em que cada exemplo de treino traz a resposta correta escrita por uma pessoa (ou por outro modelo), e o modelo aprende a reproduzi-la.

**Função no fine-tuning:** Usa a mesma perda de próximo token da Sprint 5, mas sobre textos no formato instrução-resposta.

**Relação com outros conceitos:** Inclui o [Fine-Tuning de Instruções](#1-fine-tuning-de-instruções-instruction-fine-tuning). Costuma vir antes do alinhamento por preferências (DPO, RLHF), que o repositório do livro mostra como extra.

**Exemplo:** O par "What is the capital of Italy?" → "The capital of Italy is Rome." ensina tanto o fato quanto o formato da resposta.

---

## 3. Conjunto de Instruções (Instruction Dataset)

**Tradução:** Conjunto de dados de instruções

**Definição:** Coleção de exemplos com três campos: `instruction` (o pedido), `input` (dado opcional) e `output` (a resposta esperada).

**Função no fine-tuning:** É o material de treino do Capítulo 7.

**Relação com outros conceitos:** É formatado pelo [Modelo de Prompt](#4-modelo-de-prompt-alpaca-alpaca-prompt-template) e dividido em treino, validação e teste.

**Exemplo:** O conjunto do livro tem 1.100 exemplos, divididos em 935 de treino (85%), 110 de teste (10%) e 55 de validação (5%):

```json
{"instruction": "Identify the correct spelling of the following word.",
 "input": "Ocassion",
 "output": "The correct spelling is 'Occasion.'"}
```

---

## 4. Modelo de Prompt Alpaca (Alpaca Prompt Template)

**Tradução:** Modelo de prompt no estilo Alpaca

**Definição:** Formato fixo que junta os três campos do exemplo em um único texto, com marcadores `### Instruction:`, `### Input:` e `### Response:`.

**Função no fine-tuning:** Ensina o modelo a reconhecer onde termina o pedido e onde a resposta deve começar. O mesmo formato é usado no treino e na geração.

**Relação com outros conceitos:** É aplicado pela função `format_input` a cada item do [Conjunto de Instruções](#3-conjunto-de-instruções-instruction-dataset). O livro cita o formato do Phi-3 como alternativa.

**Exemplo:**

```text
Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
Identify the correct spelling of the following word.

### Input:
Ocassion

### Response:
The correct spelling is 'Occasion.'
```

---

## 5. Função de Agrupamento Personalizada (Custom Collate Function)

**Tradução:** Função personalizada de montagem dos lotes

**Definição:** Função passada ao `DataLoader` que monta cada [Lote de Treinamento](#6-preenchimento-dinâmico-dynamic-padding): completa as sequências, cria as entradas e os alvos deslocados e marca o padding a ser ignorado.

**Função no fine-tuning:** Os exemplos de instrução têm comprimentos muito diferentes; a função evita completar tudo até o tamanho do maior exemplo do conjunto.

**Relação com outros conceitos:** Usa o [Índice Ignorado (-100)](#7-índice-ignorado-ignore-index). Substitui o `GPTDatasetV1` de janelas fixas da Sprint 2.

**Exemplo:** `partial(custom_collate_fn, device=device, allowed_max_length=1024)`.

---

## 6. Preenchimento Dinâmico (Dynamic Padding)

**Tradução:** Preenchimento por lote

**Definição:** Completar as sequências apenas até o tamanho da maior sequência **daquele lote**, e não do conjunto inteiro.

**Função no fine-tuning:** Reduz o processamento gasto com tokens de padding.

**Relação com outros conceitos:** É feito pela [Função de Agrupamento Personalizada](#5-função-de-agrupamento-personalizada-custom-collate-function). No Capítulo 6, ao contrário, todas as mensagens têm 120 tokens.

**Exemplo:** Os primeiros lotes de treino têm shapes `[8, 61]`, `[8, 76]`, `[8, 73]`, `[8, 68]` e `[8, 65]`.

---

## 7. Índice Ignorado (Ignore Index)

**Tradução:** Índice ignorado (`-100`)

**Definição:** Valor colocado nos alvos para que a `cross_entropy` do PyTorch não use aquela posição no cálculo da perda.

**Função no fine-tuning:** Impede que os tokens de padding influenciem o treino. O primeiro `<|endoftext|>` é mantido, para o modelo aprender onde a resposta termina.

**Relação com outros conceitos:** É aplicado pela [Função de Agrupamento Personalizada](#5-função-de-agrupamento-personalizada-custom-collate-function) e é o valor padrão do parâmetro `ignore_index` da `cross_entropy`.

**Exemplo:** A perda de dois alvos é 1,1269. Ao acrescentar um terceiro alvo `-100`, a perda continua 1,1269.

```text
alvos: [6, 50256, -100, -100, -100]
```

---

## 8. Token de Parada (End-of-Text Token)

**Tradução:** Token de fim de texto

**Definição:** O token `<|endoftext|>` (ID 50256), usado como sinal de que a resposta terminou.

**Função no fine-tuning:** Na geração, `generate(..., eos_id=50256)` interrompe o laço quando esse token é escolhido, em vez de gerar até o limite de tokens.

**Relação com outros conceitos:** É mantido uma vez no fim de cada resposta pelo [Índice Ignorado](#7-índice-ignorado-ignore-index). O mesmo token serve de padding no Capítulo 6.

**Exemplo:** O modelo ajustado para depois de uma frase; o modelo apenas pré-treinado quase nunca escolhe esse token e continua até os 256 tokens.

---

## 9. Extração da Resposta (Response Extraction)

**Tradução:** Extração da resposta

**Definição:** Remoção do prompt e do marcador `### Response:` do texto gerado, ficando só com a resposta do modelo.

**Função no fine-tuning:** Permite comparar a resposta do modelo com a resposta esperada.

**Relação com outros conceitos:** É o passo anterior à [Avaliação das Respostas](#10-avaliação-das-respostas-response-evaluation).

**Exemplo:**

```python
response_text = generated_text[len(input_text):].replace("### Response:", "").strip()
```

---

## 10. Avaliação das Respostas (Response Evaluation)

**Tradução:** Avaliação das respostas

**Definição:** Medição da qualidade das respostas geradas para instruções que não participaram do treino.

**Função no fine-tuning:** Não existe uma "acurácia" para texto livre, porque a mesma resposta pode ser escrita de vários jeitos. Por isso são usados métodos próprios.

**Relação com outros conceitos:** Usa o conjunto de teste e pode ser feita com [Métricas de Sobreposição](#12-métricas-de-sobreposição-overlap-metrics) ou com um [LLM Avaliador](#11-llm-como-avaliador-llm-as-a-judge).

**Exemplo:** Para "Name the author of 'Pride and Prejudice'", a resposta "The author of 'Pride and Prejudice' is Jane Austen." está certa, mesmo sendo diferente da esperada ("Jane Austen.").

---

## 11. LLM como Avaliador (LLM-as-a-Judge)

**Tradução:** Modelo de linguagem como avaliador

**Definição:** Uso de um segundo modelo, maior, para dar uma nota a cada resposta comparando-a com a resposta esperada.

**Função no fine-tuning:** É o método do livro: o Llama 3 8B, rodando localmente pelo Ollama, dá uma nota de 0 a 100 para cada resposta.

**Relação com outros conceitos:** É uma forma de [Avaliação das Respostas](#10-avaliação-das-respostas-response-evaluation) que entende sinônimos e paráfrases, ao contrário das [Métricas de Sobreposição](#12-métricas-de-sobreposição-overlap-metrics).

**Exemplo:** Prompt usado: *"Given the input … and correct output …, score the model response … on a scale from 0 to 100 … Respond with the integer number only."*

---

## 12. Métricas de Sobreposição (Overlap Metrics)

**Tradução:** Métricas de sobreposição de palavras

**Definição:** Comparação automática entre a resposta gerada e a esperada pela quantidade de palavras em comum. O F1 de palavras conta palavras compartilhadas; o ROUGE-L mede a maior sequência de palavras em comum, na mesma ordem.

**Função no fine-tuning:** Dá uma avaliação reproduzível e sem custo, sem precisar instalar outro modelo.

**Relação com outros conceitos:** Complementa o [LLM como Avaliador](#11-llm-como-avaliador-llm-as-a-judge). Tem limitações: pune respostas certas escritas com outras palavras.

**Exemplo:** "The periodic symbol for chlorine is C." tem ROUGE-L alto em relação a "… is Cl.", mesmo estando errada.

---

## 13. Máscara das Instruções (Instruction Masking)

**Tradução:** Mascaramento das instruções

**Definição:** Variante em que os tokens da instrução também recebem `-100` nos alvos, e a perda é calculada só sobre a resposta.

**Função no fine-tuning:** Faz o modelo concentrar o aprendizado em produzir a resposta. É o exercício 7.2 do livro, e não foi usada no treino principal.

**Relação com outros conceitos:** Estende o [Índice Ignorado](#7-índice-ignorado-ignore-index).

**Exemplo:** No exemplo de grafia, só os tokens de "The correct spelling is 'Occasion.'" entrariam na perda.

---

## 14. Esquecimento Catastrófico (Catastrophic Forgetting)

**Tradução:** Esquecimento catastrófico

**Definição:** Perda de habilidades gerais do modelo quando ele é ajustado intensamente em uma tarefa específica.

**Função no fine-tuning:** É o motivo de usar taxas de aprendizado baixas (5×10⁻⁵) e poucas épocas (2) no ajuste de instruções.

**Relação com outros conceitos:** É um risco do [Supervised Fine-Tuning](#2-ajuste-fino-supervisionado-supervised-fine-tuning), assim como o sobreajuste da Sprint 5.

**Exemplo:** A taxa de aprendizado do Capítulo 7 é 8 vezes menor que a do pré-treinamento da Sprint 5 (0,0004).

---

## Referência

RASCHKA, Sebastian. *Build a Large Language Model (From Scratch)*. Manning Publications, 2024. Capítulo 7 — Fine-tuning to Follow Instructions.

Código de referência: [rasbt/LLMs-from-scratch — ch07](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch07).
