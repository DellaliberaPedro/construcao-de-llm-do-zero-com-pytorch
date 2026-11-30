# Glossário Técnico Consolidado

> Capítulos 1 a 7 do livro *Build a Large Language Model (From Scratch)*, de Sebastian Raschka

Este documento reúne em um só lugar todos os termos dos glossários construídos ao longo do semestre. Cada capítulo traz a definição resumida de cada termo; a versão completa, com tradução, função no modelo, relação com outros conceitos e exemplos, está no arquivo do capítulo, indicado em cada seção.

| | |
|---|---|
| **Integrantes** | Pedro Devens Dellalibera e João Gabriel Trevisol |
| **Disciplina** | Inteligência Artificial e Sistemas Inteligentes |
| **Total de termos** | 181 |

---

## Sumário

| Capítulo | Tema | Sprint | Termos | Arquivo completo |
|---|---|---|---|---|
| [1](#capítulo-1--understanding-large-language-models) | *Understanding Large Language Models* | 0 e 1 | 37 | [capitulo_01.md](capitulo_01.md) |
| [2](#capítulo-2--working-with-text-data) | *Working with Text Data* | 2 | 22 | [capitulo_02.md](capitulo_02.md) |
| [3](#capítulo-3--coding-attention-mechanisms) | *Coding Attention Mechanisms* | 3 | 48 | [capítulo_03.md](capítulo_03.md) |
| [4](#capítulo-4--implementing-a-gpt-model-from-scratch) | *Implementing a GPT Model from Scratch* | 4 | 11 | [capítulo_04.md](capítulo_04.md) |
| [5](#capítulo-5--pretraining-on-unlabeled-data) | *Pretraining on Unlabeled Data* | 5 | 34 | [capítulo_05.md](capítulo_05.md) |
| [6](#capítulo-6--fine-tuning-for-classification) | *Fine-tuning for Classification* | 6 | 15 | [capítulo_06.md](capítulo_06.md) |
| [7](#capítulo-7--fine-tuning-to-follow-instructions) | *Fine-tuning to Follow Instructions* | 6 | 14 | [capítulo_07.md](capítulo_07.md) |

---

## Capítulo 1 — Understanding Large Language Models

Arquivo completo: [capitulo_01.md](capitulo_01.md)

| Termo | Definição |
|---|---|
| **Aprendizado Auto Supervisionado (Self-Supervised Learning)** | Forma de aprendizado de máquina em que o próprio modelo gera seus rótulos de treinamento a partir da estrutura dos dados, sem que humanos precisem rotulá-los manualmente. |
| **Aprendizado de Máquina (Machine Learning)** | Campo da IA dedicado a algoritmos capazes de aprender padrões a partir de dados e fazer previsões ou decisões, sem serem programados explicitamente para cada regra. |
| **Aprendizado Profundo (Deep Learning)** | Subcampo do aprendizado de máquina baseado em redes neurais com três ou mais camadas (redes neurais profundas), capazes de modelar padrões e abstrações complexas nos dados. |
| **Aprendizado Supervisionado (Supervised Learning)** | Paradigma tradicional de aprendizado de máquina em que o modelo é treinado com dados já rotulados por humanos (entrada + resposta correta correspondente). |
| **Arquitetura Transformer** | Arquitetura de rede neural profunda introduzida no artigo "Attention Is All You Need" (2017), composta originalmente por um encoder e um decoder conectados por mecanismos de atenção. |
| **Assistente Pessoal / Modelo de Chat (Personal Assistant / Chat Model)** | LLM ajustado por fine-tuning de instrução para responder perguntas, seguir comandos e manter conversas, como o ChatGPT. |
| **Atenção / Mecanismo de Autoatenção (Attention Mechanism / Self-Attention)** | Mecanismo central da arquitetura transformer que permite ao modelo ponderar a importância relativa de diferentes palavras de uma sequência entre si, capturando dependências de longo alcance no texto. |
| **BERT (Bidirectional Encoder Representations from Transformers)** | Família de modelos de linguagem construída sobre o submódulo encoder do transformer, treinada por meio de previsão de palavras mascaradas em uma frase. |
| **BloombergGPT** | LLM especializado no domínio financeiro. |
| **ChatGPT** | Assistente conversacional da OpenAI, criado a partir do fine-tuning de instrução do GPT-3 usando técnicas descritas no artigo do Instruct GPT. |
| **Classificador (Classifier)** | Modelo treinado para atribuir uma categoria (classe) a uma entrada de texto. |
| **CommonCrawl** | Conjunto de dados público formado por rastreamento (crawling) massivo de páginas da internet. |
| **Comportamento Emergente (Emergent Behavior)** | Capacidades que surgem espontaneamente em LLMs à medida que aumentam de escala (mais parâmetros e dados), sem terem sido explicitamente treinadas para essas tarefas — como responder perguntas em zero-shot. |
| **Decoder (Decodificador)** | Submódulo da arquitetura transformer responsável por gerar o texto de saída a partir de representações numéricas (vetores), gerando texto palavra por palavra. |
| **Dolma** | Corpus de dados aberto contendo três trilhões de tokens, criado para pesquisa em pré-treinamento de LLMs (Soldaini et al., 2024). |
| **Encoder (Codificador)** | Submódulo da arquitetura transformer responsável por processar o texto de entrada e convertê-lo em representações numéricas (vetores) que capturam sua informação contextual. |
| **Few-Shot Learning** | Capacidade de um modelo aprender a realizar uma tarefa a partir de um número pequeno de exemplos fornecidos diretamente na entrada, sem necessidade de treinamento adicional. |
| **Fine-Tuning (Ajuste Fino)** | Segunda etapa do treinamento de um LLM, na qual um modelo já pré-treinado é refinado usando um conjunto de dados menor e rotulado, voltado a uma tarefa ou domínio específico. |
| **Fine-Tuning para Classificação** | Tipo de fine-tuning em que o conjunto de dados rotulado é formado por textos associados a categorias (classes) predefinidas. |
| **Fine-Tuning por Instrução** | Tipo de fine-tuning em que o conjunto de dados rotulados é formado por pares de instrução e resposta correta. |
| **GenAI (IA Generativa)** | Termo usado para descrever sistemas de IA baseados em redes neurais profundas capazes de criar novo conteúdo — texto, imagens ou outras formas de mídia. |
| **GPT (Generative Pretrained Transformer)** | Família de modelos de linguagem construída sobre o submódulo decoder do transformer, pré-treinada na tarefa de previsão da próxima palavra e projetada para tarefas generativas. |
| **GPT-3** | Versão ampliada do modelo GPT original, com 96 camadas de transformer e 175 bilhões de parâmetros, lançada em 2020. |
| **Inteligência Artificial (Artificial Intelligence, IA)** | Campo da ciência da computação dedicado a criar sistemas capazes de realizar tarefas que normalmente exigem inteligência humana, como compreender linguagem, reconhecer padrões e tomar decisões. |
| **Instruct GPT** | Método/artigo da OpenAI que descreve como ajustar (fine-tune) um modelo GPT-3 usando um grande conjunto de dados de instruções. |
| **LLaMA** | Família de modelos de linguagem de código aberto desenvolvida pela Meta. |
| **LLM (Large Language Model / Modelo de Linguagem de Grande Porte)** | Rede neural profunda treinada em quantidades massivas de texto para compreender, gerar e responder a linguagem humana, tipicamente com dezenas ou centenas de bilhões de parâmetros. |
| **Modelo Autoregressivo (Autoregressive Model)** | Modelo que gera saídas usando suas próprias saídas anteriores como parte da entrada para as próximas previsões. |
| **Modelo de Fundação / Modelo-Base (Foundation Model / Base Model)** | LLM resultante da etapa de pré-treinamento, ainda não especializado em nenhuma tarefa específica, mas com capacidades gerais de completar textos e resolver tarefas com poucos exemplos. |
| **Modelos de Código Aberto vs. Código Fechado (Open-Source vs. Closed-Source Models)** | Distinção entre LLMs cujos pesos e/ou código são publicamente disponíveis para uso e modificação (ex.: LLaMA) e modelos cujo acesso é restrito, geralmente via API paga, sem divulgação de pesos ou arquitetura completa (ex.: GPT-4). |
| **Parâmetros** | Pesos ajustáveis de uma rede neural, otimizados durante o treinamento para que o modelo aprenda a prever a próxima palavra em uma sequência. |
| **Pré-treinamento (Pretraining)** | Primeira etapa do treinamento de um LLM, na qual o modelo é treinado em um grande volume de texto não rotulado usando aprendizado auto supervisionado, geralmente por meio da tarefa de previsão da próxima palavra. |
| **Processamento de Linguagem Natural (Natural Language Processing, PLN/NLP)** | Área da inteligência artificial voltada ao desenvolvimento de sistemas capazes de compreender, interpretar e gerar linguagem humana; os LLMs representam um avanço recente e significativo dentro desse campo. |
| **RLHF (Reinforcement Learning from Human Feedback / Aprendizado por Reforço com Feedback Humano)** | Técnica usada para refinar LLMs (como no InstructGPT/ChatGPT) a partir de avaliações humanas sobre a qualidade das respostas, ajustando o modelo para gerar saídas mais alinhadas às preferências humanas. |
| **Texto Não Rotulado / Rotulado (Unlabeled / Labeled Text)** | Texto bruto (raw), sem nenhuma informação adicional de categoria ou resposta associada (não rotulado), versus texto acompanhado de rótulos ou respostas corretas definidas (rotulado). |
| **Token / Tokenização** | Um token é a unidade de texto que um modelo lê — aproximadamente equivalente a uma palavra ou sinal de pontuação; tokenização é o processo de converter texto em tokens. |
| **Zero-Shot Learning** | Capacidade de um modelo generalizar e realizar uma tarefa completamente nova sem receber nenhum exemplo prévio específico dessa tarefa. |

---

## Capítulo 2 — Working with Text Data

Arquivo completo: [capitulo_02.md](capitulo_02.md)

| Termo | Definição |
|---|---|
| **Word Embedding (Representação Vetorial de Palavra)** | Representação numérica de uma palavra ou token como um vetor de números reais em um espaço multidimensional contínuo. |
| **Corpus de Treinamento (Training Corpus)** | Conjunto amplo de texto bruto utilizado como fonte de dados para treinar ou testar um modelo de linguagem. |
| **Tokenização (Tokenization)** | Processo de dividir um texto bruto em unidades menores (tokens), como palavras e sinais de pontuação. |
| **Token** | Unidade básica de texto produzida pela tokenização — pode ser uma palavra inteira, uma subpalavra, um sinal de pontuação ou um caractere, dependendo da estratégia usada. |
| **Vocabulário (Vocabulary)** | Conjunto de todos os tokens únicos conhecidos por um modelo, organizado como um mapeamento entre cada token e um identificador numérico único (Token ID). |
| **Token ID** | Número inteiro que representa um token dentro do vocabulário, servindo como seu identificador único. |
| **Tokens Especiais (Special Context Tokens)** | Tokens artificiais adicionados ao vocabulário para representar situações específicas do processamento, não palavras do texto original. |
| **Byte Pair Encoding – BPE (Codificação por Par de Bytes)** | Algoritmo de tokenização em subpalavras que constrói o vocabulário de forma incremental, mesclando repetidamente os pares de caracteres (ou bytes) mais frequentes de um corpus, até formar um vocabulário de tamanho fixo. |
| **Janela Deslizante (Sliding Window)** | Técnica de amostragem que percorre a sequência de Token IDs "deslizando" uma janela de tamanho fixo, gerando múltiplos pares de entrada e alvo a partir de um único texto contínuo. |
| **Par Entrada-Alvo (Input-Target Pair)** | Par formado por uma sequência de tokens de entrada e a sequência-alvo correspondente, que é a mesma sequência de entrada deslocada em uma posição. |
| **Tamanho de Contexto (Context Length / Context Size)** | Número máximo de tokens que o modelo processa de uma só vez como entrada. |
| **Stride (Passo)** | Quantidade de posições que a janela deslizante avança a cada nova amostra gerada. |
| **Camada de Embedding (Embedding Layer)** | Camada da rede neural (uma tabela de consulta/lookup table treinável) que associa cada Token ID a um vetor denso de números reais. |
| **Vetor de Embedding (Embedding Vector)** | Vetor numérico de dimensão fixa produzido pela Camada de Embedding para representar um token específico. |
| **Dimensão de Embedding (Embedding Dimension)** | Número de valores (componentes) que compõem cada Vetor de Embedding. |
| **Embedding Posicional (Positional Embedding)** | Representação vetorial que codifica a posição de um token dentro da sequência, somada ao Vetor de Embedding do token. |
| **Embedding Posicional Absoluto vs. Relativo (Absolute vs. Relative Positional Embedding)** | O absoluto associa um vetor fixo a cada posição específica (1ª, 2ª, 3ª posição, etc.); o relativo codifica a distância entre pares de tokens, em vez da posição fixa de cada um. |
| **DataLoader** | Estrutura (classe do PyTorch) responsável por organizar os pares entrada-alvo em lotes (batches), embaralhar os dados quando necessário e entregá-los ao modelo durante o treinamento. |
| **Lote / Batch** | Conjunto de várias amostras (pares entrada-alvo) agrupadas e processadas juntas em uma única passagem pela rede. |
| **Tamanho do Lote (Batch Size)** | Número de amostras (pares entrada-alvo) agrupadas em um único lote processado por vez. |
| **Tensor** | Estrutura de dados multidimensional usada pelo PyTorch para representar números — generalização de escalares (0D), vetores (1D) e matrizes (2D) para qualquer número de dimensões. |
| **Tabela de Consulta (Lookup Table)** | Estrutura que associa cada índice (Token ID) a um vetor correspondente, permitindo recuperar o vetor de um token diretamente pelo seu número identificador, sem cálculo adicional. |

---

## Capítulo 3 — Coding Attention Mechanisms

Arquivo completo: [capítulo_03.md](capítulo_03.md)

| Termo | Definição |
|---|---|
| **Dependência de Longo Alcance (Long-Range Dependency)** | Relação entre palavras que estão distantes umas das outras em uma sequência, mas que precisam ser consideradas juntas para interpretar ou gerar o texto corretamente. |
| **Rede Neural Recorrente (Recurrent Neural Network — RNN)** | Tipo de rede neural em que a saída de cada passo é realimentada como entrada do passo seguinte, processando a sequência um elemento por vez. |
| **Arquitetura Codificador–Decodificador (Encoder–Decoder)** | Estrutura com dois submódulos: o codificador lê e resume o texto de entrada, e o decodificador usa esse resumo para produzir o texto de saída. |
| **Estado Oculto (Hidden State)** | Vetor interno que uma RNN atualiza a cada passo e que funciona como a "memória" do que já foi lido na sequência. |
| **Mecanismo de Atenção (Attention Mechanism)** | Técnica que permite a um modelo acessar seletivamente diferentes partes da entrada, atribuindo a cada uma um grau de importância ao produzir uma saída. |
| **Atenção de Bahdanau (Bahdanau Attention)** | Mecanismo de atenção proposto em 2014 para RNNs, que permite ao decodificador consultar todos os estados do codificador a cada passo de geração. O nome vem do primeiro autor do artigo. |
| **Autoatenção (Self-Attention)** | Mecanismo em que cada posição de uma sequência calcula sua relevância em relação a todas as outras posições da mesma sequência, gerando uma nova representação enriquecida com esse contexto. O "auto" indica que as relações são calculadas dentro da própria entrada. |
| **Vetor de Contexto (Context Vector)** | Resultado da autoatenção para um token: uma soma ponderada dos vetores da sequência, em que os pesos indicam o quanto cada posição contribui. Pode ser visto como um embedding enriquecido. |
| **Consulta (Query) — na versão simplificada** | O elemento da sequência para o qual se está calculando o vetor de contexto no momento. Na autoatenção simplificada, a consulta é o próprio embedding do token. |
| **Produto Escalar (Dot Product)** | Operação que multiplica dois vetores elemento a elemento e soma os resultados, gerando um único número. Quanto mais alinhados os vetores, maior o valor. |
| **Pontuação de Atenção (Attention Score — ω)** | Valor intermediário, ainda não normalizado, que mede a afinidade entre a consulta e um token da sequência. |
| **Peso de Atenção (Attention Weight — α)** | Pontuação de atenção normalizada, de forma que os pesos de uma mesma consulta somem 1. Indica a fração de "atenção" que a consulta dedica a cada token. |
| **Softmax** | Função que transforma um vetor de números reais em uma distribuição de probabilidades: todos os valores ficam positivos e somam 1, e valores maiores recebem proporções exponencialmente maiores. |
| **Matriz de Atenção (Attention Matrix)** | Matriz quadrada (tokens × tokens) em que cada linha contém os pesos de atenção de uma consulta sobre todos os tokens da sequência. |
| **Parâmetro dim** | Argumento que indica ao longo de qual eixo de um tensor uma operação é aplicada. |
| **Atenção por Produto Escalar Escalado (Scaled Dot-Product Attention)** | Versão da autoatenção usada no transformer original e nos modelos GPT: projeta as entradas em consultas, chaves e valores, calcula as pontuações por produto escalar entre consultas e chaves, divide por √d_k, aplica softmax e usa os pesos para combinar os valores. |
| **Matrizes de Pesos Treináveis (W_q, W_k, W_v)** | Três matrizes de parâmetros que projetam cada embedding de entrada em um vetor de consulta, um de chave e um de valor, respectivamente. |
| **Consulta (Query — q)** | Vetor obtido multiplicando o embedding de um token por W_q. Representa "o que este token está procurando" no restante da sequência. |
| **Chave (Key — k)** | Vetor obtido multiplicando o embedding de um token por W_k. Funciona como um "índice" que indica com quais consultas aquele token combina. |
| **Valor (Value — v)** | Vetor obtido multiplicando o embedding de um token por W_v. Representa o conteúdo que o token efetivamente fornece quando recebe atenção. |
| **Fator de Escala √d_k (Scaling Factor)** | Divisão das pontuações de atenção pela raiz quadrada da dimensão dos vetores de chave antes de aplicar a softmax. |
| **Saturação da Softmax / Gradientes Muito Pequenos** | Situação em que as entradas da softmax são tão grandes que ela concentra quase todo o peso em um único elemento; nesse regime, pequenas mudanças nas entradas quase não alteram a saída, e os gradientes ficam próximos de zero. |
| **Parâmetros de Peso (Weight Parameters)** | Valores de uma rede neural que são ajustados durante o treinamento e ficam fixos depois dele. |
| **nn.Module** | Classe base do PyTorch para construir camadas e modelos; organiza parâmetros e define a passagem direta no método `forward`. |
| **nn.Parameter** | Tensor marcado como parâmetro treinável de um módulo, que o otimizador atualiza durante o treinamento. |
| **nn.Linear** | Camada do PyTorch que aplica uma transformação linear (multiplicação por uma matriz de pesos, opcionalmente somada a um viés). |
| **Viés QKV (qkv_bias)** | Argumento que liga ou desliga o vetor de viés nas camadas lineares que produzem Q, K e V. |
| **Atenção Causal / Atenção Mascarada (Causal / Masked Attention)** | Variante da autoatenção em que cada token só pode considerar a si mesmo e os tokens anteriores na sequência, nunca os posteriores. |
| **Máscara Causal (Causal Mask)** | Matriz triangular usada para anular os elementos acima da diagonal principal da matriz de atenção, correspondentes aos tokens futuros. |
| **Mascaramento com Infinito Negativo (−∞ Masking)** | Técnica de preencher as posições futuras das pontuações de atenção com −∞ antes da softmax. Como e^(−∞) = 0, essas posições recebem peso zero e as linhas já saem normalizadas. |
| **Renormalização (Renormalization)** | Divisão de cada linha da matriz de pesos mascarada pela sua própria soma, para que volte a somar 1 após os elementos futuros serem zerados. |
| **Vazamento de Informação (Information Leakage)** | Situação em que informações de tokens que deveriam estar ocultos (futuros) acabam influenciando o cálculo para o token atual. |
| **Dropout** | Técnica de regularização que zera aleatoriamente uma fração dos valores durante o treinamento e multiplica os restantes por 1/(1 − taxa) para manter a média. |
| **Overfitting (Sobreajuste)** | Quando o modelo se ajusta demais aos dados de treinamento, memorizando detalhes e ruído em vez de padrões gerais, e passa a ter pior desempenho em dados novos. |
| **Buffer (register_buffer)** | Tensor registrado em um `nn.Module` que faz parte do estado do módulo, mas não é um parâmetro treinável. |
| **Operação In-Place** | Operação do PyTorch que modifica o tensor diretamente, sem criar uma cópia; identificada por um sublinhado no final do nome. |
| **Entrada em Lote (Batched Input)** | Tensor que agrupa várias sequências de entrada, com formato (lote, número de tokens, dimensão do embedding). |
| **Atenção Multi-Cabeça (Multi-Head Attention)** | Extensão da atenção causal em que vários mecanismos de atenção independentes (cabeças) são executados em paralelo, cada um com suas próprias projeções, e suas saídas são combinadas. |
| **Cabeça de Atenção (Attention Head)** | Uma instância individual do mecanismo de atenção, com seu próprio conjunto de matrizes de consulta, chave e valor. |
| **Subespaço de Representação (Representation Subspace)** | Parte do espaço vetorial total em que uma cabeça de atenção opera, definida pelas suas próprias projeções lineares. |
| **MultiHeadAttentionWrapper** | Implementação intuitiva da atenção multi-cabeça que cria uma lista de módulos `CausalAttention` e concatena suas saídas. |
| **Dimensão da Cabeça (head_dim)** | Número de dimensões dos vetores de consulta, chave e valor dentro de cada cabeça, calculado como `d_out // num_heads`. |
| **Divisão de Pesos (Weight Splits)** | Estratégia da classe `MultiHeadAttention`: em vez de ter matrizes separadas por cabeça, usa uma única projeção grande para Q, K e V e depois divide o resultado entre as cabeças com reformatação do tensor. |
| **Reformatação e Transposição de Tensores (view e transpose)** | `.view` muda o formato de um tensor sem alterar seus dados; `.transpose` troca a posição de duas dimensões. |
| **Multiplicação de Matrizes em Lote (Batched Matrix Multiplication)** | Multiplicação aplicada a tensores com mais de duas dimensões, em que o PyTorch multiplica as duas últimas dimensões e repete a operação para todas as dimensões anteriores. |
| **contiguous()** | Método que reorganiza os dados de um tensor na memória para que fiquem em ordem contínua. |
| **Projeção de Saída (Output Projection — out_proj)** | Camada linear aplicada após a combinação das cabeças, misturando as informações vindas de cada uma. |
| **Comprimento de Contexto (context_length)** | Número máximo de tokens que o modelo consegue processar de uma vez. |

---

## Capítulo 4 — Implementing a GPT Model from Scratch

Arquivo completo: [capítulo_04.md](capítulo_04.md)

| Termo | Definição |
|---|---|
| **Transformer** | Arquitetura de rede neural introduzida em *"Attention Is All You Need"* (2017). Baseia-se inteiramente em mecanismos de atenção, sem camadas recorrentes ou convolucionais, e é capaz de processar toda a sequência em paralelo. |
| **Transformer Block** | Unidade repetível da arquitetura que combina Multi-Head Attention, Layer Normalization, FeedForward Network e conexões residuais, seguindo a ordem *Pre-LayerNorm*. |
| **LayerNorm (Layer Normalization)** | Técnica que normaliza as ativações de uma camada para média 0 e variância 1 ao longo da dimensão de embedding. Em seguida, aplica uma escala e um deslocamento aprendíveis (`scale` e `shift`). |
| **Conexões Residuais (Shortcut Connections)** | Técnica que soma a entrada de uma subcamada diretamente à sua saída (`x + sublayer(x)`), criando um "atalho" para o gradiente durante o *backpropagation*. |
| **FeedForward Network** | Rede neural densa de duas camadas lineares que expande a dimensão de embedding em 4x e depois volta ao tamanho original, com uma ativação [GELU](#6-gelu-gaussian-error-linear-unit) entre elas. |
| **GELU (Gaussian Error Linear Unit)** | Função de ativação suave e diferenciável em todos os pontos. É uma aproximação da ReLU baseada na distribuição normal cumulativa. |
| **Dropout** | Técnica de regularização que zera aleatoriamente uma fração das ativações durante o treinamento, com probabilidade definida por `drop_rate`. |
| **Logits** | Saída bruta (não normalizada) da última camada do modelo, com um valor numérico para cada token possível do vocabulário. |
| **Language Model Head (LM Head)** | Camada linear final do modelo, sem viés (*bias*), que projeta a saída de dimensão `emb_dim` para o tamanho do vocabulário (`vocab_size`). |
| **Inferência** | Processo de usar um modelo, já treinado ou (nesta sprint) ainda não treinado, para produzir uma saída a partir de uma entrada, sem atualizar seus pesos. |
| **Geração Autorregressiva** | Processo de gerar uma sequência de texto token a token, em que cada novo token é previsto com base em todos os tokens gerados anteriormente. |

---

## Capítulo 5 — Pretraining on Unlabeled Data

Arquivo completo: [capítulo_05.md](capítulo_05.md)

| Termo | Definição |
|---|---|
| **Pré-treinamento (Pretraining)** | Primeira etapa de treinamento de um LLM. Os pesos do modelo, que começam aleatórios, são ajustados sobre texto não rotulado para que o modelo aprenda a prever o próximo token de uma sequência. |
| **Rótulo Auto-gerado (Self-generated Label)** | O alvo de cada posição é simplesmente o token seguinte do texto. O rótulo não é anotado por uma pessoa: ele é obtido deslocando a sequência de entrada em uma posição. |
| **Probabilidade do Token-Alvo (Target Probability)** | Valor que o modelo atribui, depois da softmax sobre os logits, ao token que de fato aparece na posição seguinte do texto. |
| **Log-Probabilidade (Log Probability)** | Logaritmo natural da probabilidade do token-alvo. Transforma valores muito pequenos (como 10⁻⁵) em números negativos de magnitude moderada (como −11). |
| **Cross-Entropy Loss (Perda de Entropia Cruzada)** | Medida da diferença entre a distribuição prevista pelo modelo e a distribuição correta, em que o token-alvo tem probabilidade 1. Na prática, é a média negativa das log-probabilidades dos tokens-alvo. |
| **Perplexidade (Perplexity)** | Exponencial da cross-entropy loss. Pode ser lida como o número de tokens entre os quais o modelo está "em dúvida" em cada previsão. |
| **Conjunto de Treinamento e de Validação (Training and Validation Sets)** | Divisão do texto em duas partes: uma usada para ajustar os pesos (treino) e outra, nunca usada no ajuste, usada apenas para medir o desempenho (validação). |
| **Perda de um Lote e de um DataLoader (Batch Loss and Loader Loss)** | `calc_loss_batch` calcula a cross-entropy de um único lote; `calc_loss_loader` percorre os lotes de um DataLoader e devolve a média das perdas. |
| **Época (Epoch)** | Uma passagem completa por todos os lotes do conjunto de treinamento. |
| **Passo de Treinamento (Training Step)** | Processamento de um único lote: calcular a perda, retropropagar o gradiente e atualizar os pesos uma vez. |
| **Tokens Vistos (Tokens Seen)** | Contador acumulado do número de tokens de entrada que o modelo já processou durante o treinamento. |
| **Retropropagação (Backpropagation)** | Algoritmo que calcula o gradiente da perda em relação a cada peso do modelo, aplicando a regra da cadeia da saída para a entrada. |
| **Gradiente e zero_grad (Gradient and zero_grad)** | O gradiente é o vetor de derivadas parciais da perda em relação aos pesos. `optimizer.zero_grad()` zera esses valores antes de cada novo lote. |
| **Taxa de Aprendizado (Learning Rate)** | Hiperparâmetro que controla o tamanho de cada atualização dos pesos na direção indicada pelo gradiente. |
| **Decaimento de Pesos (Weight Decay)** | Termo de regularização que, a cada atualização, puxa os pesos levemente em direção a zero. |
| **Otimizador (Optimizer)** | Algoritmo que usa os gradientes para atualizar os pesos do modelo, seguindo uma regra de atualização específica. |
| **AdamW** | Variante do otimizador Adam que mantém médias móveis do gradiente e do seu quadrado para adaptar o passo de cada peso, e aplica o decaimento de pesos separadamente. |
| **Modos de Treinamento e de Avaliação (train() e eval())** | `model.train()` ativa o comportamento de treinamento (dropout ligado); `model.eval()` desativa o dropout para avaliar ou gerar texto. |
| **Avaliação Periódica (evaluate_model)** | Rotina chamada em intervalos regulares que calcula as perdas de treino e de validação sem alterar os pesos. |
| **Frequência de Avaliação (eval_freq e eval_iter)** | `eval_freq` define a cada quantos passos a avaliação é feita; `eval_iter` define quantos lotes são usados para estimar cada perda. |
| **Sobreajuste (Overfitting)** | Situação em que o modelo se ajusta tanto aos dados de treino que passa a decorá-los, piorando ou estagnando nos dados que não viu. |
| **Curva de Perda (Loss Curve)** | Gráfico das perdas de treino e de validação ao longo das épocas (ou dos tokens vistos). |
| **Estratégia de Decodificação (Decoding Strategy)** | Regra usada na geração para escolher o próximo token a partir da distribuição de probabilidades do modelo. |
| **Decodificação Gulosa (Greedy Decoding)** | Estratégia que escolhe sempre o token de maior probabilidade (`argmax`). |
| **Amostragem Probabilística (Probabilistic Sampling)** | Estratégia que sorteia o próximo token de acordo com as probabilidades do modelo, em vez de pegar sempre o mais provável. |
| **Escalonamento por Temperatura (Temperature Scaling)** | Divisão dos logits por um número T antes da softmax. |
| **Amostragem Top-k (Top-k Sampling)** | Estratégia que mantém apenas os k tokens de maior logit, coloca −∞ nos demais e só então aplica a softmax e o sorteio. |
| **Semente Aleatória e Reprodutibilidade (Random Seed)** | Valor inicial do gerador de números aleatórios. Fixá-lo com `torch.manual_seed` faz o PyTorch repetir a mesma sequência de sorteios. |
| **Checkpoint** | Arquivo que guarda o estado do treinamento em um momento: os pesos do modelo e, quando se quer retomar o treino, também o estado do otimizador. |
| **state_dict** | Dicionário do PyTorch que associa o nome de cada camada aos seus tensores de parâmetros (ou, no otimizador, ao seu estado interno). |
| **torch.save e torch.load** | Funções do PyTorch que gravam objetos em disco e os leem de volta. O parâmetro `weights_only=True` restringe a leitura a tensores e tipos simples. |
| **Retomada do Treinamento (Continued Pretraining)** | Carregar um checkpoint com modelo e otimizador e seguir treinando a partir do ponto em que se parou. |
| **Pesos Pré-treinados (Pretrained Weights)** | Parâmetros de um modelo treinado previamente por outra organização, em grande volume de dados, disponibilizados para reuso. |
| **Compartilhamento de Pesos (Weight Tying)** | Uso da mesma matriz para a camada de embedding de tokens (`tok_emb`) e para a camada de saída (`out_head`). |

---

## Capítulo 6 — Fine-tuning for Classification

Arquivo completo: [capítulo_06.md](capítulo_06.md)

| Termo | Definição |
|---|---|
| **Fine-Tuning (Ajuste Fino)** | Continuação do treinamento de um modelo que já foi pré-treinado, agora com dados de uma tarefa específica, para adaptar seu comportamento a essa tarefa. |
| **Pesos Pré-treinados (Pretrained Weights)** | Valores dos parâmetros de um modelo que já passou pelo pré-treinamento em um grande volume de texto. No projeto, são os pesos do GPT-2 publicados pela OpenAI. |
| **Transferência de Aprendizado (Transfer Learning)** | Reaproveitamento do conhecimento aprendido em uma tarefa (prever o próximo token em textos gerais) para resolver outra tarefa (classificar mensagens, seguir instruções). |
| **Fine-Tuning para Classificação (Classification Fine-Tuning)** | Adaptação de um modelo de linguagem para atribuir cada texto a uma classe de um conjunto fixo, em vez de gerar texto. |
| **Cabeça de Classificação (Classification Head)** | Camada de saída que substitui o `out_head` original. Em vez de 50.257 saídas (uma por token), tem uma saída por classe. |
| **Camadas Congeladas (Frozen Layers)** | Camadas cujos parâmetros têm `requires_grad = False` e, por isso, não são alteradas pelo otimizador durante o ajuste. |
| **Parâmetros Treináveis (Trainable Parameters)** | Parâmetros que recebem gradiente e são atualizados pelo otimizador. |
| **Posição do Token Usado na Classificação (Last Token)** | Escolha de qual posição da saída do modelo é usada para classificar. O livro usa a última posição: `model(x)[:, -1, :]`. |
| **Associação de Pesos (Weight Mapping)** | Processo de copiar cada tensor do arquivo da OpenAI para o componente correspondente do `GPTModel`, ajustando nomes e formatos. |
| **Acurácia de Classificação (Classification Accuracy)** | Proporção de exemplos cuja classe prevista é igual à classe correta. |
| **Conjunto de Avaliação (Evaluation Dataset)** | Dados que não participam do ajuste dos pesos e servem para medir o desempenho: o conjunto de validação (acompanhado durante o treino) e o de teste (usado só no fim). |
| **Balanceamento de Classes (Class Balancing)** | Ajuste do conjunto de dados para que as classes tenham a mesma quantidade de exemplos. |
| **Precisão, Revocação e F1-score (Precision, Recall and F1-score)** | A precisão é a proporção de mensagens marcadas como spam que realmente eram spam. A revocação é a proporção de spams reais que foram encontrados. O F1 é a média harmônica das duas. |
| **Matriz de Confusão (Confusion Matrix)** | Tabela que cruza a classe real com a classe prevista, contando verdadeiros positivos (VP), verdadeiros negativos (VN), falsos positivos (FP) e falsos negativos (FN). |
| **Lote de Treinamento (Training Batch)** | Grupo de exemplos processados juntos em um passo de treinamento. Todos os exemplos de um lote precisam ter o mesmo comprimento. |

---

## Capítulo 7 — Fine-tuning to Follow Instructions

Arquivo completo: [capítulo_07.md](capítulo_07.md)

| Termo | Definição |
|---|---|
| **Fine-Tuning de Instruções (Instruction Fine-Tuning)** | Ajuste de um modelo pré-treinado com pares de instrução e resposta, para que ele passe a responder pedidos escritos em linguagem natural. |
| **Ajuste Fino Supervisionado (Supervised Fine-Tuning)** | Ajuste em que cada exemplo de treino traz a resposta correta escrita por uma pessoa (ou por outro modelo), e o modelo aprende a reproduzi-la. |
| **Conjunto de Instruções (Instruction Dataset)** | Coleção de exemplos com três campos: `instruction` (o pedido), `input` (dado opcional) e `output` (a resposta esperada). |
| **Modelo de Prompt Alpaca (Alpaca Prompt Template)** | Formato fixo que junta os três campos do exemplo em um único texto, com marcadores `### Instruction:`, `### Input:` e `### Response:`. |
| **Função de Agrupamento Personalizada (Custom Collate Function)** | Função passada ao `DataLoader` que monta cada [Lote de Treinamento](#6-preenchimento-dinâmico-dynamic-padding): completa as sequências, cria as entradas e os alvos deslocados e marca o padding a ser ignorado. |
| **Preenchimento Dinâmico (Dynamic Padding)** | Completar as sequências apenas até o tamanho da maior sequência **daquele lote**, e não do conjunto inteiro. |
| **Índice Ignorado (Ignore Index)** | Valor colocado nos alvos para que a `cross_entropy` do PyTorch não use aquela posição no cálculo da perda. |
| **Token de Parada (End-of-Text Token)** | O token `<\|endoftext\|>` (ID 50256), usado como sinal de que a resposta terminou. |
| **Extração da Resposta (Response Extraction)** | Remoção do prompt e do marcador `### Response:` do texto gerado, ficando só com a resposta do modelo. |
| **Avaliação das Respostas (Response Evaluation)** | Medição da qualidade das respostas geradas para instruções que não participaram do treino. |
| **LLM como Avaliador (LLM-as-a-Judge)** | Uso de um segundo modelo, maior, para dar uma nota a cada resposta comparando-a com a resposta esperada. |
| **Métricas de Sobreposição (Overlap Metrics)** | Comparação automática entre a resposta gerada e a esperada pela quantidade de palavras em comum. O F1 de palavras conta palavras compartilhadas; o ROUGE-L mede a maior sequência de palavras em comum, na mesma ordem. |
| **Máscara das Instruções (Instruction Masking)** | Variante em que os tokens da instrução também recebem `-100` nos alvos, e a perda é calculada só sobre a resposta. |
| **Esquecimento Catastrófico (Catastrophic Forgetting)** | Perda de habilidades gerais do modelo quando ele é ajustado intensamente em uma tarefa específica. |

---

## Referência

RASCHKA, Sebastian. *Build a Large Language Model (From Scratch)*. Manning Publications, 2024.

Código de referência: [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch).
