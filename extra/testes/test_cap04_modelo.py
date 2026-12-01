import torch

from conftest import CFG_124M, CFG_PEQUENO


def test_layernorm_normaliza(s51):
    ln = s51.LayerNorm(emb_dim=5)
    saida = ln(torch.randn(3, 5) * 10 + 4)
    assert torch.allclose(saida.mean(dim=-1), torch.zeros(3), atol=1e-5)
    assert torch.allclose(saida.var(dim=-1, unbiased=False), torch.ones(3), atol=1e-3)


def test_gelu(s51):
    gelu = s51.GELU()
    assert gelu(torch.tensor(0.0)).item() == 0.0
    assert abs(gelu(torch.tensor(3.0)).item() - 3.0) < 0.01
    assert gelu(torch.tensor(-3.0)).item() < 0


def test_bloco_preserva_o_formato(s51):
    bloco = s51.TransformerBlock(CFG_PEQUENO)
    x = torch.rand(2, 5, CFG_PEQUENO["emb_dim"])
    assert bloco(x).shape == x.shape


def test_parametros_do_gpt2_124m(s51):
    modelo = s51.GPTModel(CFG_124M)
    total = sum(p.numel() for p in modelo.parameters())
    assert total == 163_009_536
    assert total - modelo.out_head.weight.numel() == 124_412_160
    assert sum(p.numel() for p in modelo.trf_blocks[0].parameters()) == 7_085_568


def test_saida_do_modelo(s51):
    modelo = s51.GPTModel(CFG_PEQUENO)
    ids = torch.randint(0, 50257, (2, 7))
    assert modelo(ids).shape == (2, 7, 50257)
