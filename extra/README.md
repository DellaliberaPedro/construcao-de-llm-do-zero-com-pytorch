# Extra

Material **além do que o enunciado pede**, feito depois da entrega da Sprint 6. Nada aqui altera o código, os
resultados ou os relatórios das sprints: os scripts desta pasta apenas **importam** as funções de `src/`.

| Pasta | O que é | Equivalente no repositório do livro |
|---|---|---|
| `chat/` | Interface de chat para o modelo ajustado com instruções no Capítulo 7 | `ch07/06_user_interface` |
| `testes/` | Testes automatizados (pytest) dos componentes dos Capítulos 2 a 7 | `tests.py` de cada capítulo |

O arquivo `carregar.py` importa os scripts de `src/` pelo caminho, já que nomes como `7,2.py` não podem ser
importados com `import`.

## Chat

O chat usa o modelo salvo pelo `7,2.py` (`src/Sprint 6/gpt2-small124M-sft.pth`, que não vai para o Git).
Por isso, rode antes, uma vez:

```
python "src/Sprint 6/7,2.py"
```

Depois, a partir da raiz do repositório:

```
python extra/chat/app_web.py
```

O navegador abre em `http://localhost:8000` com uma página de chat. Para usar pelo terminal:

```
python extra/chat/chat_terminal.py
```

O livro usa a biblioteca Chainlit para a interface, mas ela ainda não suporta o Python 3.14. A nossa versão usa
apenas a biblioteca padrão do Python (`http.server`) e funciona em qualquer versão.

**O que esperar.** É o GPT-2 de 124 milhões de parâmetros ajustado com 935 exemplos no formato Alpaca. Ele
responde bem a instruções simples em inglês (antônimos, voz ativa/passiva, reescrever frases) e erra perguntas
de conhecimento com frases bem formadas, como discutido na análise da Sprint 6. Cada mensagem é independente:
o modelo não lembra da conversa, porque foi treinado com pares isolados de instrução e resposta.

## Testes

```
python -m pip install -r extra/requirements-extra.txt
python -m pytest extra/testes -v
```

São 25 testes, que rodam em poucos segundos no CPU e não baixam os pesos do GPT-2. Eles conferem, entre outras
coisas:

- que o alvo é a entrada deslocada em um token e que, com stride 1, amostras = N − C (Capítulo 2);
- que a máscara causal impede a atenção de olhar o futuro e que o número de cabeças não muda os parâmetros (Capítulo 3);
- que o GPT-2 124M tem 163.009.536 parâmetros, ou 124.412.160 com weight tying, e 7.085.568 por bloco (Capítulo 4);
- que a perda do modelo sem treino é próxima de ln(50.257) e que a geração gulosa é determinística (Capítulo 5);
- que liberar o último bloco deixa 7.090.946 parâmetros treináveis, como no livro (Capítulo 6);
- que a `custom_collate_fn` troca o preenchimento por −100, exceto o primeiro token de fim de texto (Capítulo 7).
