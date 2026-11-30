# Glossário Técnico — Capítulo 6

> *Fine-tuning for Classification*

Glossário elaborado a partir da leitura do Capítulo 6 do livro **Build a Large Language Model (From Scratch)**, de Sebastian Raschka. Ele cobre:

- o uso de **pesos pré-treinados** do GPT-2 e a associação de cada tensor à arquitetura do projeto;
- a **transferência de aprendizado** e o ajuste fino para **classificação** de mensagens (spam ou não spam);
- a **cabeça de classificação**, as **camadas congeladas** e os **parâmetros treináveis**;
- a preparação dos dados em **lotes** e a avaliação com **acurácia**, precisão, revocação e F1.

Seguindo o enunciado da Sprint 6, cada termo apresenta sua definição, sua **função no fine-tuning** e sua relação com os demais componentes do modelo.

| | |
|---|---|
| **Integrantes** | Pedro Devens Dellalibera e João Gabriel Trevisol |
| **Disciplina** | Inteligência Artificial e Sistemas Inteligentes |

---

## Sumário

1. [Fine-Tuning (Ajuste Fino)](#1-fine-tuning-ajuste-fino)
2. [Pesos Pré-treinados (Pretrained Weights)](#2-pesos-pré-treinados-pretrained-weights)
3. [Transferência de Aprendizado (Transfer Learning)](#3-transferência-de-aprendizado-transfer-learning)
4. [Fine-Tuning para Classificação (Classification Fine-Tuning)](#4-fine-tuning-para-classificação-classification-fine-tuning)
5. [Cabeça de Classificação (Classification Head)](#5-cabeça-de-classificação-classification-head)
6. [Camadas Congeladas (Frozen Layers)](#6-camadas-congeladas-frozen-layers)
7. [Parâmetros Treináveis (Trainable Parameters)](#7-parâmetros-treináveis-trainable-parameters)
8. [Posição do Token Usado na Classificação (Last Token)](#8-posição-do-token-usado-na-classificação-last-token)
9. [Associação de Pesos (Weight Mapping)](#9-associação-de-pesos-weight-mapping)
10. [Acurácia de Classificação (Classification Accuracy)](#10-acurácia-de-classificação-classification-accuracy)
11. [Conjunto de Avaliação (Evaluation Dataset)](#11-conjunto-de-avaliação-evaluation-dataset)
12. [Balanceamento de Classes (Class Balancing)](#12-balanceamento-de-classes-class-balancing)
13. [Precisão, Revocação e F1-score (Precision, Recall and F1-score)](#13-precisão-revocação-e-f1-score-precision-recall-and-f1-score)
14. [Matriz de Confusão (Confusion Matrix)](#14-matriz-de-confusão-confusion-matrix)
15. [Lote de Treinamento (Training Batch)](#15-lote-de-treinamento-training-batch)

---

## 1. Fine-Tuning (Ajuste Fino)

**Tradução:** Ajuste fino

**Definição:** Continuação do treinamento de um modelo que já foi pré-treinado, agora com dados de uma tarefa específica, para adaptar seu comportamento a essa tarefa.

**Função no fine-tuning:** É o processo central dos Capítulos 6 e 7. Em vez de treinar do zero, parte-se dos pesos do GPT-2 e ajusta-se apenas o necessário para classificar mensagens ou seguir instruções.

**Relação com outros conceitos:** Depende de [Pesos Pré-treinados](#2-pesos-pré-treinados-pretrained-weights) e é uma forma de [Transfer Learning](#3-transferência-de-aprendizado-transfer-learning). Tem duas variantes no livro: [Classification Fine-Tuning](#4-fine-tuning-para-classificação-classification-fine-tuning) e Instruction Fine-Tuning (Capítulo 7).

**Exemplo:** O GPT-2 124M, depois de 5 épocas de ajuste sobre 1.045 mensagens, passa a separar spam de mensagens normais.

---

## 2. Pesos Pré-treinados (Pretrained Weights)

**Tradução:** Pesos pré-treinados

**Definição:** Valores dos parâmetros de um modelo que já passou pelo pré-treinamento em um grande volume de texto. No projeto, são os pesos do GPT-2 publicados pela OpenAI.

**Função no fine-tuning:** São o ponto de partida do ajuste. Trazem o conhecimento de língua aprendido em cerca de 40 GB de texto, que o modelo treinado do zero na Sprint 5 não tinha.

**Relação com outros conceitos:** São carregados no mesmo `GPTModel` das Sprints 4 e 5 pela [Associação de Pesos](#9-associação-de-pesos-weight-mapping). Opõem-se aos pesos aleatórios da inicialização.

**Exemplo:** No *The Verdict*, o modelo com pesos aleatórios tem perda de validação ≈ 11,0 e o mesmo modelo com os pesos da OpenAI ≈ 3,56, sem nunca ter visto o texto.

---

## 3. Transferência de Aprendizado (Transfer Learning)

**Tradução:** Transferência de aprendizado

**Definição:** Reaproveitamento do conhecimento aprendido em uma tarefa (prever o próximo token em textos gerais) para resolver outra tarefa (classificar mensagens, seguir instruções).

**Função no fine-tuning:** Explica por que poucos exemplos bastam: o modelo já sabe representar frases, e o ajuste só precisa ensinar a nova tarefa.

**Relação com outros conceitos:** É o princípio por trás do [Fine-Tuning](#1-fine-tuning-ajuste-fino). Fica evidente comparando pesos pré-treinados com pesos aleatórios nos experimentos.

**Exemplo:** No experimento 10 do repositório do livro, o mesmo classificador treinado a partir de pesos aleatórios generaliza pior no teste (93,67%) do que o que parte dos pesos pré-treinados.

---

## 4. Fine-Tuning para Classificação (Classification Fine-Tuning)

**Tradução:** Ajuste fino para classificação

**Definição:** Adaptação de um modelo de linguagem para atribuir cada texto a uma classe de um conjunto fixo, em vez de gerar texto.

**Função no fine-tuning:** É a tarefa do Capítulo 6: classificar mensagens SMS como spam (1) ou não spam (0).

**Relação com outros conceitos:** Troca a camada de saída por uma [Classification Head](#5-cabeça-de-classificação-classification-head), usa [Frozen Layers](#6-camadas-congeladas-frozen-layers) e é avaliado pela [Classification Accuracy](#10-acurácia-de-classificação-classification-accuracy).

**Exemplo:** A mensagem "You are a winner you have been specially selected to receive $1000 cash" deve sair como `spam`.

---

## 5. Cabeça de Classificação (Classification Head)

**Tradução:** Cabeça de classificação

**Definição:** Camada de saída que substitui o `out_head` original. Em vez de 50.257 saídas (uma por token), tem uma saída por classe.

**Função no fine-tuning:** Transforma o vetor de 768 dimensões do último token em dois logits: não spam e spam.

**Relação com outros conceitos:** É sempre um dos [Parâmetros Treináveis](#7-parâmetros-treináveis-trainable-parameters), porque começa com pesos aleatórios. Usa a saída do [Último Token](#8-posição-do-token-usado-na-classificação-last-token).

**Exemplo:**

```python
model.out_head = torch.nn.Linear(in_features=768, out_features=2)
```

---

## 6. Camadas Congeladas (Frozen Layers)

**Tradução:** Camadas congeladas

**Definição:** Camadas cujos parâmetros têm `requires_grad = False` e, por isso, não são alteradas pelo otimizador durante o ajuste.

**Função no fine-tuning:** Preservam o conhecimento pré-treinado, reduzem o custo e diminuem o risco de sobreajuste com poucos dados.

**Relação com outros conceitos:** O complemento delas são os [Parâmetros Treináveis](#7-parâmetros-treináveis-trainable-parameters). No livro, ficam congelados os 11 primeiros blocos Transformer e os embeddings.

**Exemplo:**

```python
for param in model.parameters():
    param.requires_grad = False
for param in model.trf_blocks[-1].parameters():
    param.requires_grad = True
```

---

## 7. Parâmetros Treináveis (Trainable Parameters)

**Tradução:** Parâmetros treináveis

**Definição:** Parâmetros que recebem gradiente e são atualizados pelo otimizador.

**Função no fine-tuning:** Definem quanto do modelo é adaptado. No livro: o último bloco Transformer, a `final_norm` e a nova cabeça.

**Relação com outros conceitos:** São o oposto das [Camadas Congeladas](#6-camadas-congeladas-frozen-layers). Quantos e quais ficam treináveis é um dos experimentos da sprint.

**Exemplo:** Com o último bloco, a `final_norm` e a cabeça liberados, são cerca de 7,1 milhões de parâmetros treináveis em 124 milhões (≈ 6%).

---

## 8. Posição do Token Usado na Classificação (Last Token)

**Tradução:** Último token

**Definição:** Escolha de qual posição da saída do modelo é usada para classificar. O livro usa a última posição: `model(x)[:, -1, :]`.

**Função no fine-tuning:** Por causa da máscara causal, só o último token "viu" a mensagem inteira, então ele é o que tem mais informação para decidir a classe.

**Relação com outros conceitos:** Liga-se à Máscara Causal (Capítulo 3) e à [Classification Head](#5-cabeça-de-classificação-classification-head).

**Exemplo:** No experimento 2 do repositório do livro, usar o primeiro token derruba a acurácia de teste de 95% para 75%.

---

## 9. Associação de Pesos (Weight Mapping)

**Tradução:** Associação dos pesos ao modelo

**Definição:** Processo de copiar cada tensor do arquivo da OpenAI para o componente correspondente do `GPTModel`, ajustando nomes e formatos.

**Função no fine-tuning:** Permite usar os pesos do GPT-2 na arquitetura construída do zero no projeto.

**Relação com outros conceitos:** Carrega os [Pesos Pré-treinados](#2-pesos-pré-treinados-pretrained-weights). Exige `context_length = 1024` e `qkv_bias = True`, como no GPT-2 original.

**Exemplo:** `h.0.attn.c_attn.weight` tem shape `(768, 2304)`. Ela é dividida em três (`torch.chunk`) para formar `W_query`, `W_key` e `W_value`, e cada parte é transposta, porque a OpenAI guarda as camadas como `[entrada, saída]` e o `nn.Linear` como `[saída, entrada]`.

---

## 10. Acurácia de Classificação (Classification Accuracy)

**Tradução:** Acurácia de classificação

**Definição:** Proporção de exemplos cuja classe prevista é igual à classe correta.

**Função no fine-tuning:** É a métrica principal do Capítulo 6, mais fácil de interpretar do que a perda.

**Relação com outros conceitos:** É calculada no [Conjunto de Avaliação](#11-conjunto-de-avaliação-evaluation-dataset) e complementada por [Precisão, Revocação e F1](#13-precisão-revocação-e-f1-score-precision-recall-and-f1-score).

**Exemplo:** Antes do ajuste, a acurácia fica perto de 50% (um chute entre duas classes). Depois, o livro reporta cerca de 97% em treino e validação e 95% em teste.

---

## 11. Conjunto de Avaliação (Evaluation Dataset)

**Tradução:** Conjunto de avaliação

**Definição:** Dados que não participam do ajuste dos pesos e servem para medir o desempenho: o conjunto de validação (acompanhado durante o treino) e o de teste (usado só no fim).

**Função no fine-tuning:** Mostra se o modelo generaliza para mensagens que nunca viu.

**Relação com outros conceitos:** Vem do [Balanceamento e Divisão dos Dados](#12-balanceamento-de-classes-class-balancing). É onde se calcula a [Classification Accuracy](#10-acurácia-de-classificação-classification-accuracy).

**Exemplo:** No Capítulo 6, 70% das mensagens vão para treino (1.045), 10% para validação (149) e 20% para teste (300).

---

## 12. Balanceamento de Classes (Class Balancing)

**Tradução:** Balanceamento de classes

**Definição:** Ajuste do conjunto de dados para que as classes tenham a mesma quantidade de exemplos.

**Função no fine-tuning:** Evita que o modelo acerte "por maioria". Sem balanceamento, responder sempre "não spam" daria 87% de acurácia.

**Relação com outros conceitos:** Prepara os dados para o [Conjunto de Avaliação](#11-conjunto-de-avaliação-evaluation-dataset) e torna a [Acurácia](#10-acurácia-de-classificação-classification-accuracy) uma métrica justa.

**Exemplo:** A base original tem 4.825 mensagens normais e 747 spams. O livro sorteia 747 mensagens normais para igualar.

---

## 13. Precisão, Revocação e F1-score (Precision, Recall and F1-score)

**Tradução:** Precisão, revocação e medida F1

**Definição:** A precisão é a proporção de mensagens marcadas como spam que realmente eram spam. A revocação é a proporção de spams reais que foram encontrados. O F1 é a média harmônica das duas.

**Função no fine-tuning:** Mostram que tipo de erro o classificador comete, o que a acurácia sozinha esconde.

**Relação com outros conceitos:** São calculados a partir da [Matriz de Confusão](#14-matriz-de-confusão-confusion-matrix) e complementam a [Classification Accuracy](#10-acurácia-de-classificação-classification-accuracy).

**Exemplo:** Um filtro com revocação baixa deixa spam passar; um com precisão baixa joga mensagens normais no lixo.

---

## 14. Matriz de Confusão (Confusion Matrix)

**Tradução:** Matriz de confusão

**Definição:** Tabela que cruza a classe real com a classe prevista, contando verdadeiros positivos (VP), verdadeiros negativos (VN), falsos positivos (FP) e falsos negativos (FN).

**Função no fine-tuning:** Mostra exatamente onde o modelo erra.

**Relação com outros conceitos:** É a base de [Precisão, Revocação e F1](#13-precisão-revocação-e-f1-score-precision-recall-and-f1-score).

**Exemplo:** FP = mensagem normal classificada como spam; FN = spam classificado como mensagem normal.

---

## 15. Lote de Treinamento (Training Batch)

**Tradução:** Lote de treinamento

**Definição:** Grupo de exemplos processados juntos em um passo de treinamento. Todos os exemplos de um lote precisam ter o mesmo comprimento.

**Função no fine-tuning:** Permite processar vários exemplos em paralelo. No Capítulo 6, as mensagens são completadas com o token `<|endoftext|>` (ID 50256) até 120 tokens, o tamanho da maior mensagem de treino.

**Relação com outros conceitos:** No Capítulo 7, o comprimento passa a variar de lote para lote, com a função de agrupamento personalizada (`custom_collate_fn`).

**Exemplo:** Cada lote de classificação tem shape `[8, 120]` (8 mensagens de 120 tokens) e rótulos de shape `[8]`. São 130 lotes de treino.

---

## Referência

RASCHKA, Sebastian. *Build a Large Language Model (From Scratch)*. Manning Publications, 2024. Capítulo 6 — Fine-tuning for Classification.

Código de referência: [rasbt/LLMs-from-scratch — ch06](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch06).
