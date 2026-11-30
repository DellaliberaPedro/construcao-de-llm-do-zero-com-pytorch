import json
import math
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import tiktoken
from safetensors.torch import load_file

BASE_DIR = Path(__file__).resolve().parents[2]
PASTA_SPRINT = Path(__file__).resolve().parent
PASTA_DADOS = BASE_DIR / "data" / "sprint6"
PASTA_RESULTADOS = BASE_DIR / "relatório" / "Sprint 6" / "resultados"


class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})

        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1: i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader_v1(txt, batch_size=4, max_length=256,
                         stride=128, shuffle=True, drop_last=True,
                         num_workers=0):
    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        drop_last=drop_last, num_workers=num_workers
    )
    return dataloader


class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert (d_out % num_heads == 0), "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key   = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        attn_scores = queries @ keys.transpose(2, 3)
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context_vec = (attn_weights @ values).transpose(1, 2)
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)
        return context_vec


class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) *
            (x + 0.044715 * torch.pow(x, 3))
        ))


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"], d_out=cfg["emb_dim"],
            context_length=cfg["context_length"], num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"], qkv_bias=cfg["qkv_bias"],
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut
        return x


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )

        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits


def generate_text_simple(model, idx, max_new_tokens, context_size):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]
        probas = torch.softmax(logits, dim=-1)
        idx_next = torch.argmax(probas, dim=-1, keepdim=True)
        idx = torch.cat((idx, idx_next), dim=1)
    return idx


def escolher_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def carregar_texto():
    with open(BASE_DIR / "data" / "the-verdict.txt", "r", encoding="utf-8") as f:
        return f.read()


def criar_loaders(text_data, batch_size, context_length, train_ratio=0.90):
    split_idx = int(train_ratio * len(text_data))
    train_data = text_data[:split_idx]
    val_data = text_data[split_idx:]

    train_loader = create_dataloader_v1(
        train_data, batch_size=batch_size, max_length=context_length,
        stride=context_length, drop_last=True, shuffle=True, num_workers=0,
    )
    val_loader = create_dataloader_v1(
        val_data, batch_size=batch_size, max_length=context_length,
        stride=context_length, drop_last=False, shuffle=False, num_workers=0,
    )
    return train_loader, val_loader


def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)
    return encoded_tensor


def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0)
    return tokenizer.decode(flat.tolist())


def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())
    return loss


def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break
    return total_loss / num_batches


def generate(model, idx, max_new_tokens, context_size, temperature=0.0, top_k=None, eos_id=None):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]

        if top_k is not None:
            top_logits, _ = torch.topk(logits, top_k)
            min_val = top_logits[:, -1]
            logits = torch.where(
                logits < min_val,
                torch.tensor(float("-inf")).to(logits.device),
                logits
            )

        if temperature > 0.0:
            logits = logits / temperature
            logits = logits - logits.max(dim=-1, keepdim=True).values
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)

        if eos_id is not None and idx_next.item() == eos_id:
            break

        idx = torch.cat((idx, idx_next), dim=1)

    return idx


def salvar_json(dados, nome):
    PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    with open(PASTA_RESULTADOS / nome, "w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False, indent=2)


BASE_CONFIG = {
    "vocab_size": 50257,
    "context_length": 1024,
    "drop_rate": 0.0,
    "qkv_bias": True,
}

model_configs = {
    "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}

URL_DIR = {
    "gpt2-small (124M)": "gpt2",
    "gpt2-medium (355M)": "gpt2-medium",
    "gpt2-large (774M)": "gpt2-large",
    "gpt2-xl (1558M)": "gpt2-xl",
}


def baixar_pesos_gpt2(nome_modelo):
    arquivo = PASTA_SPRINT / f"model-{URL_DIR[nome_modelo]}.safetensors"
    if not arquivo.exists():
        url = f"https://huggingface.co/openai-community/{URL_DIR[nome_modelo]}/resolve/main/model.safetensors"
        print("Baixando", url)
        urllib.request.urlretrieve(url, arquivo)
    return load_file(str(arquivo))


def assign(left, right):
    if left.shape != right.shape:
        raise ValueError(f"Shape mismatch. Left: {left.shape}, Right: {right.shape}")
    return torch.nn.Parameter(right.detach())


def load_weights_into_gpt(gpt, params):
    gpt.pos_emb.weight = assign(gpt.pos_emb.weight, params["wpe.weight"])
    gpt.tok_emb.weight = assign(gpt.tok_emb.weight, params["wte.weight"])

    for b in range(len(gpt.trf_blocks)):
        q_w, k_w, v_w = torch.chunk(
            params[f"h.{b}.attn.c_attn.weight"], 3, axis=-1)
        gpt.trf_blocks[b].att.W_query.weight = assign(
            gpt.trf_blocks[b].att.W_query.weight, q_w.T)
        gpt.trf_blocks[b].att.W_key.weight = assign(
            gpt.trf_blocks[b].att.W_key.weight, k_w.T)
        gpt.trf_blocks[b].att.W_value.weight = assign(
            gpt.trf_blocks[b].att.W_value.weight, v_w.T)

        q_b, k_b, v_b = torch.chunk(
            params[f"h.{b}.attn.c_attn.bias"], 3, axis=-1)
        gpt.trf_blocks[b].att.W_query.bias = assign(
            gpt.trf_blocks[b].att.W_query.bias, q_b)
        gpt.trf_blocks[b].att.W_key.bias = assign(
            gpt.trf_blocks[b].att.W_key.bias, k_b)
        gpt.trf_blocks[b].att.W_value.bias = assign(
            gpt.trf_blocks[b].att.W_value.bias, v_b)

        gpt.trf_blocks[b].att.out_proj.weight = assign(
            gpt.trf_blocks[b].att.out_proj.weight,
            params[f"h.{b}.attn.c_proj.weight"].T)
        gpt.trf_blocks[b].att.out_proj.bias = assign(
            gpt.trf_blocks[b].att.out_proj.bias,
            params[f"h.{b}.attn.c_proj.bias"])

        gpt.trf_blocks[b].ff.layers[0].weight = assign(
            gpt.trf_blocks[b].ff.layers[0].weight,
            params[f"h.{b}.mlp.c_fc.weight"].T)
        gpt.trf_blocks[b].ff.layers[0].bias = assign(
            gpt.trf_blocks[b].ff.layers[0].bias,
            params[f"h.{b}.mlp.c_fc.bias"])
        gpt.trf_blocks[b].ff.layers[2].weight = assign(
            gpt.trf_blocks[b].ff.layers[2].weight,
            params[f"h.{b}.mlp.c_proj.weight"].T)
        gpt.trf_blocks[b].ff.layers[2].bias = assign(
            gpt.trf_blocks[b].ff.layers[2].bias,
            params[f"h.{b}.mlp.c_proj.bias"])

        gpt.trf_blocks[b].norm1.scale = assign(
            gpt.trf_blocks[b].norm1.scale,
            params[f"h.{b}.ln_1.weight"])
        gpt.trf_blocks[b].norm1.shift = assign(
            gpt.trf_blocks[b].norm1.shift,
            params[f"h.{b}.ln_1.bias"])
        gpt.trf_blocks[b].norm2.scale = assign(
            gpt.trf_blocks[b].norm2.scale,
            params[f"h.{b}.ln_2.weight"])
        gpt.trf_blocks[b].norm2.shift = assign(
            gpt.trf_blocks[b].norm2.shift,
            params[f"h.{b}.ln_2.bias"])

    gpt.final_norm.scale = assign(gpt.final_norm.scale, params["ln_f.weight"])
    gpt.final_norm.shift = assign(gpt.final_norm.shift, params["ln_f.bias"])
    gpt.out_head.weight = assign(gpt.out_head.weight, params["wte.weight"])


def carregar_gpt2(nome_modelo="gpt2-small (124M)"):
    cfg = BASE_CONFIG.copy()
    cfg.update(model_configs[nome_modelo])
    modelo = GPTModel(cfg)
    load_weights_into_gpt(modelo, baixar_pesos_gpt2(nome_modelo))
    modelo.eval()
    return modelo, cfg


MAPEAMENTO = [
    ("wte.weight", "tok_emb.weight", "copia direta"),
    ("wpe.weight", "pos_emb.weight", "copia direta"),
    ("h.{b}.attn.c_attn.weight", "att.W_query / W_key / W_value (.weight)", "divide em 3 (torch.chunk) e transpoe"),
    ("h.{b}.attn.c_attn.bias", "att.W_query / W_key / W_value (.bias)", "divide em 3 (torch.chunk)"),
    ("h.{b}.attn.c_proj.weight", "att.out_proj.weight", "transpoe"),
    ("h.{b}.attn.c_proj.bias", "att.out_proj.bias", "copia direta"),
    ("h.{b}.mlp.c_fc.weight", "ff.layers[0].weight", "transpoe"),
    ("h.{b}.mlp.c_fc.bias", "ff.layers[0].bias", "copia direta"),
    ("h.{b}.mlp.c_proj.weight", "ff.layers[2].weight", "transpoe"),
    ("h.{b}.mlp.c_proj.bias", "ff.layers[2].bias", "copia direta"),
    ("h.{b}.ln_1.weight / .bias", "norm1.scale / norm1.shift", "copia direta"),
    ("h.{b}.ln_2.weight / .bias", "norm2.scale / norm2.shift", "copia direta"),
    ("ln_f.weight / .bias", "final_norm.scale / final_norm.shift", "copia direta"),
    ("wte.weight", "out_head.weight", "mesma matriz do tok_emb (weight tying)"),
]


def top5_proximo_token(modelo, tokenizer, contexto):
    with torch.no_grad():
        logits = modelo(text_to_token_ids(contexto, tokenizer))[0, -1, :]
    probas = torch.softmax(logits, dim=-1)
    valores, indices = torch.topk(probas, 5)
    p = probas[probas > 0]
    entropia = float(-(p * torch.log(p)).sum())
    return [(tokenizer.decode([i]), v) for i, v in zip(indices.tolist(), valores.tolist())], entropia


if __name__ == "__main__":
    device = escolher_device()
    print("Device:", device)
    print("PyTorch:", torch.__version__)
    tokenizer = tiktoken.get_encoding("gpt2")
    contexto = "Every effort moves you"

    nome_modelo = "gpt2-small (124M)"
    cfg = BASE_CONFIG.copy()
    cfg.update(model_configs[nome_modelo])
    print("Configuracao:", cfg)

    params = baixar_pesos_gpt2(nome_modelo)

    print("\n=== Pesos publicados pela OpenAI (formato safetensors) ===")
    print("Tensores no arquivo:", len(params))
    for chave in ["wte.weight", "wpe.weight", "h.0.attn.c_attn.weight", "h.0.attn.c_attn.bias",
                  "h.0.attn.c_proj.weight", "h.0.mlp.c_fc.weight", "h.0.mlp.c_proj.weight",
                  "h.0.ln_1.weight", "ln_f.weight"]:
        print(f"  {chave:<26} {tuple(params[chave].shape)}")

    print("\n=== Associacao: OpenAI -> nosso GPTModel ===")
    for origem, destino, operacao in MAPEAMENTO:
        print(f"  {origem:<28} -> {destino:<42} ({operacao})")

    c_attn = params["h.0.attn.c_attn.weight"]
    q_w, k_w, v_w = torch.chunk(c_attn, 3, axis=-1)
    print("\nExemplo no bloco 0:")
    print("  c_attn.weight:", tuple(c_attn.shape), "-> 3 partes de", tuple(q_w.shape),
          "-> transposta", tuple(q_w.T.shape), "= W_query.weight")
    print("  A OpenAI guarda as camadas como Conv1D [entrada, saida]; o nn.Linear guarda [saida, entrada].")

    torch.manual_seed(123)
    modelo_aleatorio = GPTModel(cfg)
    modelo_aleatorio.eval()

    modelo_pre = GPTModel(cfg)
    load_weights_into_gpt(modelo_pre, params)
    modelo_pre.eval()

    conferencias = {
        "W_query do bloco 0": torch.equal(modelo_pre.trf_blocks[0].att.W_query.weight, q_w.T),
        "W_value do bloco 0": torch.equal(modelo_pre.trf_blocks[0].att.W_value.weight, v_w.T),
        "out_head igual ao tok_emb": torch.equal(modelo_pre.out_head.weight, modelo_pre.tok_emb.weight),
    }
    print("\n=== Conferencia da associacao ===")
    for nome, ok in conferencias.items():
        print(f"  {nome}: {ok}")

    total = sum(p.numel() for p in modelo_pre.parameters())
    unicos = total - modelo_pre.out_head.weight.numel()
    print(f"Parametros do modelo: {total:,} | unicos (out_head = tok_emb): {unicos:,}")

    print("\n=== Geracao: pesos aleatorios x pesos pre-treinados ===")
    textos = {}
    for nome, modelo in [("aleatorio", modelo_aleatorio), ("pre-treinado", modelo_pre)]:
        ids = generate(model=modelo, idx=text_to_token_ids(contexto, tokenizer),
                       max_new_tokens=25, context_size=cfg["context_length"])
        greedy = token_ids_to_text(ids, tokenizer)
        torch.manual_seed(123)
        ids = generate(model=modelo, idx=text_to_token_ids(contexto, tokenizer),
                       max_new_tokens=25, context_size=cfg["context_length"], top_k=50, temperature=1.5)
        amostrado = token_ids_to_text(ids, tokenizer)
        top5, ent = top5_proximo_token(modelo, tokenizer, contexto)
        textos[nome] = {"greedy": greedy, "top_k50_T1_5": amostrado, "top5": top5, "entropia": ent}
        print(f"\n[{nome}]")
        print("  greedy:", repr(greedy))
        print("  top_k=50, T=1,5:", repr(amostrado))
        print(f"  proximo token (entropia {ent:.2f}):",
              ", ".join(f"{t!r} {p:.3f}" for t, p in top5))

    print("\n=== Perda no the-verdict.txt (mesmos loaders da Sprint 5) ===")
    torch.manual_seed(123)
    train_loader, val_loader = criar_loaders(carregar_texto(), batch_size=2, context_length=256)
    perdas = {}
    for nome, modelo in [("aleatorio", modelo_aleatorio), ("pre-treinado", modelo_pre)]:
        modelo.to(device)
        with torch.no_grad():
            tr = calc_loss_loader(train_loader, modelo, device)
            vl = calc_loss_loader(val_loader, modelo, device)
        modelo.to("cpu")
        perdas[nome] = {"train_loss": tr, "val_loss": vl,
                        "perplexidade_val": math.exp(vl)}
        print(f"  {nome:<13} treino {tr:.3f} | validacao {vl:.3f} | perplexidade val {math.exp(vl):.1f}")

    salvar_json({
        "device": str(device),
        "pytorch": torch.__version__,
        "config": cfg,
        "tensores_no_arquivo": len(params),
        "mapeamento": MAPEAMENTO,
        "conferencias": conferencias,
        "parametros": total,
        "parametros_unicos": unicos,
        "textos": textos,
        "perdas_the_verdict": perdas,
    }, "6_1_pesos_pretreinados.json")
    print("\nResultados salvos em:", PASTA_RESULTADOS / "6_1_pesos_pretreinados.json")
