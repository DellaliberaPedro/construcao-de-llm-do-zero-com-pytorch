import torch


def test_formato_da_saida(s51):
    mha = s51.MultiHeadAttention(d_in=16, d_out=24, context_length=10, dropout=0.0, num_heads=4)
    x = torch.rand(2, 6, 16)
    assert mha(x).shape == (2, 6, 24)


def test_cabecas_nao_mudam_o_numero_de_parametros(s51):
    contagens = set()
    for cabecas in (1, 2, 4, 8):
        mha = s51.MultiHeadAttention(d_in=64, d_out=64, context_length=10, dropout=0.0, num_heads=cabecas)
        contagens.add(sum(p.numel() for p in mha.parameters()))
    assert len(contagens) == 1


def test_mascara_causal_nao_olha_o_futuro(s51):
    mha = s51.MultiHeadAttention(d_in=8, d_out=8, context_length=10, dropout=0.0, num_heads=2)
    mha.eval()
    x = torch.rand(1, 6, 8)
    x_alterado = x.clone()
    x_alterado[0, 4:] = torch.rand(2, 8)
    with torch.no_grad():
        antes, depois = mha(x), mha(x_alterado)
    assert torch.allclose(antes[0, :4], depois[0, :4])
    assert not torch.allclose(antes[0, 4:], depois[0, 4:])
