import torch


def test_formato_alpaca(s72):
    com = s72.format_input({"instruction": "Convert to passive voice.", "input": "The chef cooks the meal."})
    sem = s72.format_input({"instruction": "What is the capital of Denmark?", "input": ""})
    assert com.startswith("Below is an instruction that describes a task.")
    assert "### Instruction:\nConvert to passive voice." in com
    assert com.endswith("### Input:\nThe chef cooks the meal.")
    assert "### Input:" not in sem


def test_collate_mascara_o_preenchimento(s72):
    entradas, alvos = s72.custom_collate_fn([[0, 1, 2, 3, 4], [5, 6], [7, 8, 9]])
    assert entradas.tolist() == [[0, 1, 2, 3, 4],
                                 [5, 6, 50256, 50256, 50256],
                                 [7, 8, 9, 50256, 50256]]
    assert alvos.tolist() == [[1, 2, 3, 4, 50256],
                              [6, 50256, -100, -100, -100],
                              [8, 9, 50256, -100, -100]]


def test_collate_corta_no_limite(s72):
    entradas, alvos = s72.custom_collate_fn([[1, 2, 3, 4, 5, 6]], allowed_max_length=4)
    assert entradas.shape == alvos.shape == (1, 4)


def test_perda_ignora_menos_100():
    logits = torch.tensor([[-1.0, 1.0], [-0.5, 1.5], [0.5, 0.2]])
    alvos = torch.tensor([0, 1, 1])
    alvos_ignorando = torch.tensor([0, 1, -100])
    perda_dois = torch.nn.functional.cross_entropy(logits[:2], alvos[:2])
    assert torch.isclose(torch.nn.functional.cross_entropy(logits, alvos_ignorando), perda_dois)
    assert not torch.isclose(torch.nn.functional.cross_entropy(logits, alvos), perda_dois)


def test_metricas_de_sobreposicao(s73):
    certo = "The opposite of 'rich' is 'poor'."
    assert s73.f1_palavras(certo, certo) == 1.0
    assert s73.rouge_l(certo, certo) == 1.0
    assert s73.f1_palavras("cumulonimbus", "tropical rainforest") == 0.0
    assert s73.rouge_l("a b c d", "d c b a") < s73.f1_palavras("a b c d", "d c b a")
