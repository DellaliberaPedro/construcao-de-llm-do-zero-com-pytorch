import math

import torch

from conftest import CFG_PEQUENO


def test_perda_inicial_perto_do_chute_uniforme(s51):
    modelo = s51.GPTModel(CFG_PEQUENO)
    modelo.eval()
    x = torch.randint(0, 50257, (4, 16))
    y = torch.randint(0, 50257, (4, 16))
    with torch.no_grad():
        perda = s51.calc_loss_batch(x, y, modelo, "cpu").item()
    assert abs(perda - math.log(50257)) < 0.5


def test_texto_ida_e_volta(s51, tokenizer):
    ids = s51.text_to_token_ids("Every effort moves you", tokenizer)
    assert ids.shape == (1, 4)
    assert s51.token_ids_to_text(ids, tokenizer) == "Every effort moves you"


def test_geracao_gulosa_e_deterministica(s51):
    modelo = s51.GPTModel(CFG_PEQUENO)
    modelo.eval()
    inicio = torch.tensor([[15496, 11, 314, 716]])
    a = s51.generate_text_simple(modelo, inicio, max_new_tokens=6, context_size=CFG_PEQUENO["context_length"])
    b = s51.generate_text_simple(modelo, inicio, max_new_tokens=6, context_size=CFG_PEQUENO["context_length"])
    assert a.shape == (1, 10)
    assert torch.equal(a, b)
    assert torch.equal(a[:, :4], inicio)


def test_uma_etapa_de_treino_reduz_a_perda(s51):
    modelo = s51.GPTModel(CFG_PEQUENO)
    otimizador = torch.optim.AdamW(modelo.parameters(), lr=1e-3)
    x = torch.randint(0, 50257, (2, 8))
    y = torch.randint(0, 50257, (2, 8))
    perdas = []
    for _ in range(5):
        otimizador.zero_grad()
        perda = s51.calc_loss_batch(x, y, modelo, "cpu")
        perda.backward()
        otimizador.step()
        perdas.append(perda.item())
    assert perdas[-1] < perdas[0]
