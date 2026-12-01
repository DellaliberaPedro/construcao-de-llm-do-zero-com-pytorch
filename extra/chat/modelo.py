import sys
from pathlib import Path

import tiktoken
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from carregar import RAIZ, script

s72 = script(6, "7,2")
ARQUIVO_MODELO = RAIZ / "src" / "Sprint 6" / "gpt2-small124M-sft.pth"


def carregar_modelo():
    if not ARQUIVO_MODELO.exists():
        sys.exit(f"Modelo nao encontrado em {ARQUIVO_MODELO}.\n"
                 "Rode antes: python \"src/Sprint 6/7,2.py\"")
    device = s72.escolher_device()
    cfg = s72.BASE_CONFIG.copy()
    cfg.update(s72.model_configs[s72.CHOOSE_MODEL])
    modelo = s72.GPTModel(cfg)
    modelo.load_state_dict(torch.load(ARQUIVO_MODELO, map_location=device, weights_only=True))
    modelo.to(device)
    modelo.eval()
    return modelo, cfg, device, tiktoken.get_encoding("gpt2")


def responder(modelo, cfg, device, tokenizer, instrucao, entrada="", max_new_tokens=128):
    torch.manual_seed(123)
    return s72.gerar_resposta(modelo, {"instruction": instrucao, "input": entrada}, tokenizer,
                              device, cfg["context_length"], max_new_tokens)
