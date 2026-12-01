import pandas as pd
import torch

from conftest import CFG_124M, CFG_PEQUENO


def test_balanceamento_e_divisao(s63):
    df = pd.DataFrame({"Label": ["ham"] * 80 + ["spam"] * 20, "Text": [f"msg {i}" for i in range(100)]})
    balanceado = s63.create_balanced_dataset(df)
    assert (balanceado["Label"] == "ham").sum() == (balanceado["Label"] == "spam").sum() == 20
    treino, validacao, teste = s63.random_split(balanceado, 0.7, 0.1)
    assert (len(treino), len(validacao), len(teste)) == (28, 4, 8)


def test_dataset_preenche_ate_o_maior_texto(s63, tokenizer, tmp_path):
    arquivo = tmp_path / "spam.csv"
    pd.DataFrame({"Label": [0, 1], "Text": ["Hi", "Free entry in 2 a wkly comp to win FA Cup"]}).to_csv(arquivo, index=False)
    dataset = s63.SpamDataset(arquivo, tokenizer)
    x0, y0 = dataset[0]
    x1, y1 = dataset[1]
    assert x0.shape == x1.shape == (dataset.max_length,)
    assert x0[-1].item() == 50256
    assert (y0.item(), y1.item()) == (0, 1)


def test_cabeca_de_classificacao(s63):
    modelo = s63.preparar_classificador(s63.GPTModel(CFG_PEQUENO), CFG_PEQUENO["emb_dim"])
    ids = torch.randint(0, 50257, (3, 10))
    assert modelo(ids).shape == (3, 10, 2)
    assert modelo(ids)[:, -1, :].shape == (3, 2)


def test_parametros_treinaveis_do_livro(s63):
    cfg = dict(CFG_124M, qkv_bias=True)
    total, treinaveis = s63.contar_parametros(s63.preparar_classificador(s63.GPTModel(cfg), 768))
    assert treinaveis == 7_090_946
    assert total == 124_441_346
    _, so_cabeca = s63.contar_parametros(s63.preparar_classificador(s63.GPTModel(cfg), 768, "last_layer"))
    assert so_cabeca == 1_538
