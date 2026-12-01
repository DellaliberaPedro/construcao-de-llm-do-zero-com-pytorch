import sys
from pathlib import Path

import pytest
import tiktoken
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from carregar import script

CFG_PEQUENO = {"vocab_size": 50257, "context_length": 32, "emb_dim": 64,
               "n_heads": 4, "n_layers": 2, "drop_rate": 0.0, "qkv_bias": False}
CFG_124M = {"vocab_size": 50257, "context_length": 1024, "emb_dim": 768,
            "n_heads": 12, "n_layers": 12, "drop_rate": 0.1, "qkv_bias": False}


@pytest.fixture(scope="session")
def s51():
    return script(5, "5,1")


@pytest.fixture(scope="session")
def s63():
    return script(6, "6,3")


@pytest.fixture(scope="session")
def s72():
    return script(6, "7,2")


@pytest.fixture(scope="session")
def s73():
    return script(6, "7,3")


@pytest.fixture(scope="session")
def tokenizer():
    return tiktoken.get_encoding("gpt2")


@pytest.fixture(autouse=True)
def semente():
    torch.manual_seed(123)
