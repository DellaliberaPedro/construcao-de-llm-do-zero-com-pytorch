import json
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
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


def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)
    return encoded_tensor


def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0)
    return tokenizer.decode(flat.tolist())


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


def download_and_unzip_spam_data(url, zip_path, extracted_path, data_file_path):
    if data_file_path.exists():
        print(f"{data_file_path} ja existe, pulando o download.")
        return

    urllib.request.urlretrieve(url, zip_path)

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extracted_path)

    original_file_path = Path(extracted_path) / "SMSSpamCollection"
    os.rename(original_file_path, data_file_path)
    print(f"Arquivo baixado e salvo como {data_file_path}")


def create_balanced_dataset(df):
    num_spam = df[df["Label"] == "spam"].shape[0]
    ham_subset = df[df["Label"] == "ham"].sample(num_spam, random_state=123)
    balanced_df = pd.concat([ham_subset, df[df["Label"] == "spam"]])
    return balanced_df


def random_split(df, train_frac, validation_frac):
    df = df.sample(frac=1, random_state=123).reset_index(drop=True)

    train_end = int(len(df) * train_frac)
    validation_end = train_end + int(len(df) * validation_frac)

    train_df = df[:train_end]
    validation_df = df[train_end:validation_end]
    test_df = df[validation_end:]

    return train_df, validation_df, test_df


class SpamDataset(Dataset):
    def __init__(self, csv_file, tokenizer, max_length=None, pad_token_id=50256):
        self.data = pd.read_csv(csv_file)

        self.encoded_texts = [
            tokenizer.encode(text) for text in self.data["Text"]
        ]

        if max_length is None:
            self.max_length = self._longest_encoded_length()
        else:
            self.max_length = max_length
            self.encoded_texts = [
                encoded_text[:self.max_length]
                for encoded_text in self.encoded_texts
            ]

        self.encoded_texts = [
            encoded_text + [pad_token_id] * (self.max_length - len(encoded_text))
            for encoded_text in self.encoded_texts
        ]

    def __getitem__(self, index):
        encoded = self.encoded_texts[index]
        label = self.data.iloc[index]["Label"]
        return (
            torch.tensor(encoded, dtype=torch.long),
            torch.tensor(label, dtype=torch.long)
        )

    def __len__(self):
        return len(self.data)

    def _longest_encoded_length(self):
        return max(len(encoded_text) for encoded_text in self.encoded_texts)


def preparar_dados_spam():
    PASTA_DADOS.mkdir(parents=True, exist_ok=True)
    zip_path = PASTA_DADOS / "sms_spam_collection.zip"
    extracted_path = PASTA_DADOS / "sms_spam_collection"
    data_file_path = extracted_path / "SMSSpamCollection.tsv"

    try:
        url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
        download_and_unzip_spam_data(url, zip_path, extracted_path, data_file_path)
    except Exception as e:
        print(f"Endereco principal falhou: {e}. Tentando o endereco reserva...")
        url = "https://f001.backblazeb2.com/file/LLMs-from-scratch/sms%2Bspam%2Bcollection.zip"
        download_and_unzip_spam_data(url, zip_path, extracted_path, data_file_path)

    df = pd.read_csv(data_file_path, sep="\t", header=None, names=["Label", "Text"])
    balanced_df = create_balanced_dataset(df)
    balanced_df["Label"] = balanced_df["Label"].map({"ham": 0, "spam": 1})

    train_df, validation_df, test_df = random_split(balanced_df, 0.7, 0.1)
    train_df.to_csv(PASTA_DADOS / "train.csv", index=None)
    validation_df.to_csv(PASTA_DADOS / "validation.csv", index=None)
    test_df.to_csv(PASTA_DADOS / "test.csv", index=None)
    return df, balanced_df, train_df, validation_df, test_df


def criar_loaders_spam(tokenizer, batch_size=8):
    train_dataset = SpamDataset(PASTA_DADOS / "train.csv", max_length=None, tokenizer=tokenizer)
    val_dataset = SpamDataset(PASTA_DADOS / "validation.csv",
                              max_length=train_dataset.max_length, tokenizer=tokenizer)
    test_dataset = SpamDataset(PASTA_DADOS / "test.csv",
                               max_length=train_dataset.max_length, tokenizer=tokenizer)

    torch.manual_seed(123)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=0, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, num_workers=0, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, num_workers=0, drop_last=False)
    return train_loader, val_loader, test_loader, train_dataset


def preparar_classificador(model, emb_dim, camadas_treinaveis="last_block", num_classes=2):
    for param in model.parameters():
        param.requires_grad = False

    torch.manual_seed(123)
    model.out_head = torch.nn.Linear(in_features=emb_dim, out_features=num_classes)

    if camadas_treinaveis == "last_layer":
        pass
    elif camadas_treinaveis in ("last_block", "last_two_blocks"):
        for param in model.trf_blocks[-1].parameters():
            param.requires_grad = True
        for param in model.final_norm.parameters():
            param.requires_grad = True
        if camadas_treinaveis == "last_two_blocks":
            for param in model.trf_blocks[-2].parameters():
                param.requires_grad = True
    elif camadas_treinaveis == "all":
        for param in model.parameters():
            param.requires_grad = True
    else:
        raise ValueError("camadas_treinaveis invalido: " + camadas_treinaveis)
    return model


def classify_review(text, model, tokenizer, device, max_length=None, pad_token_id=50256):
    model.eval()

    input_ids = tokenizer.encode(text)
    supported_context_length = model.pos_emb.weight.shape[0]

    input_ids = input_ids[:min(max_length, supported_context_length)]
    assert max_length is not None, "max_length precisa ser informado"
    input_ids += [pad_token_id] * (max_length - len(input_ids))
    input_tensor = torch.tensor(input_ids, device=device).unsqueeze(0)

    with torch.no_grad():
        logits = model(input_tensor)[:, -1, :]
    predicted_label = torch.argmax(logits, dim=-1).item()

    return "spam" if predicted_label == 1 else "not spam"


def prever_loader(data_loader, model, device):
    model.eval()
    previstos, reais = [], []
    with torch.no_grad():
        for input_batch, target_batch in data_loader:
            logits = model(input_batch.to(device))[:, -1, :]
            previstos += torch.argmax(logits, dim=-1).tolist()
            reais += target_batch.tolist()
    return previstos, reais


def metricas_classificacao(previstos, reais):
    vp = sum(1 for p, r in zip(previstos, reais) if p == 1 and r == 1)
    vn = sum(1 for p, r in zip(previstos, reais) if p == 0 and r == 0)
    fp = sum(1 for p, r in zip(previstos, reais) if p == 1 and r == 0)
    fn = sum(1 for p, r in zip(previstos, reais) if p == 0 and r == 1)
    acuracia = (vp + vn) / len(reais)
    precisao = vp / (vp + fp) if vp + fp else 0.0
    revocacao = vp / (vp + fn) if vp + fn else 0.0
    f1 = 2 * precisao * revocacao / (precisao + revocacao) if precisao + revocacao else 0.0
    return {"acuracia": acuracia, "precisao": precisao, "revocacao": revocacao, "f1": f1,
            "matriz_confusao": {"VP": vp, "VN": vn, "FP": fp, "FN": fn}}


def imprimir_metricas(nome, m):
    mc = m["matriz_confusao"]
    print(f"\n[{nome}]")
    print(f"  Acuracia:  {m['acuracia'] * 100:.2f}%")
    print(f"  Precisao:  {m['precisao'] * 100:.2f}%  (das mensagens marcadas como spam, quantas eram spam)")
    print(f"  Revocacao: {m['revocacao'] * 100:.2f}%  (dos spams reais, quantos foram encontrados)")
    print(f"  F1-score:  {m['f1'] * 100:.2f}%")
    print("  Matriz de confusao:        previsto ham | previsto spam")
    print(f"    real ham  (0)          {mc['VN']:>12} | {mc['FP']:>13}")
    print(f"    real spam (1)          {mc['FN']:>12} | {mc['VP']:>13}")


MENSAGENS_TESTE = [
    "You are a winner you have been specially selected to receive $1000 cash or a $2000 award.",
    "Hey, just wanted to check if we're still on for dinner tonight? Let me know!",
    "Congratulations! You've won a free iPhone. Click here to claim your prize now!",
    "Can you send me the notes from today's class?",
    "URGENT! Your account has been suspended. Call 0800 123 456 now to reactivate it.",
    "Parabens! Voce ganhou um premio de R$ 1000, clique no link para resgatar.",
]


if __name__ == "__main__":
    device = escolher_device()
    print("Device:", device)
    tokenizer = tiktoken.get_encoding("gpt2")
    caminho = PASTA_SPRINT / "review_classifier.pth"
    if not caminho.exists():
        print("Modelo nao encontrado. Rode primeiro o 6,3.py.")
        sys.exit(1)
    if not (PASTA_DADOS / "train.csv").exists():
        preparar_dados_spam()
    train_loader, val_loader, test_loader, train_dataset = criar_loaders_spam(tokenizer)
    max_length = train_dataset.max_length

    print("\n=== ANTES 1: GPT-2 pre-treinado, sem fine-tuning, recebendo a pergunta como texto ===")
    modelo_base, cfg = carregar_gpt2("gpt2-small (124M)")
    pergunta = ("Is the following text 'spam'? Answer with 'yes' or 'no':"
                " 'You are a winner you have been specially selected to receive $1000 cash"
                " or a $2000 award.'")
    ids = generate_text_simple(modelo_base, text_to_token_ids(pergunta, tokenizer),
                               max_new_tokens=23, context_size=cfg["context_length"])
    resposta_base = token_ids_to_text(ids, tokenizer)[len(pergunta):]
    print("Resposta do modelo:", repr(resposta_base))

    print("\n=== ANTES 2: mesma arquitetura com a cabeca de 2 classes ainda sem treino ===")
    preparar_classificador(modelo_base, cfg["emb_dim"], "last_block")
    modelo_base.to(device)
    prev, reais = prever_loader(test_loader, modelo_base, device)
    m_antes = metricas_classificacao(prev, reais)
    imprimir_metricas("Teste, antes do fine-tuning", m_antes)

    print("\n=== DEPOIS: modelo ajustado pelo 6,3.py ===")
    checkpoint = torch.load(caminho, map_location=device, weights_only=True)
    modelo = GPTModel(checkpoint["cfg"])
    modelo.out_head = torch.nn.Linear(checkpoint["cfg"]["emb_dim"], 2)
    modelo.load_state_dict(checkpoint["model_state_dict"])
    modelo.to(device)
    modelo.eval()

    resultados = {}
    for nome, loader in [("treino", train_loader), ("validacao", val_loader), ("teste", test_loader)]:
        prev, reais = prever_loader(loader, modelo, device)
        resultados[nome] = metricas_classificacao(prev, reais)
    imprimir_metricas("Treino", resultados["treino"])
    imprimir_metricas("Validacao", resultados["validacao"])
    imprimir_metricas("Teste (dados que nao participaram do treino)", resultados["teste"])

    print("\n=== Mensagens do teste que o modelo errou ===")
    df_teste = pd.read_csv(PASTA_DADOS / "test.csv")
    prev_teste, _ = prever_loader(test_loader, modelo, device)
    erros = []
    for texto, real, previsto in zip(df_teste["Text"], df_teste["Label"], prev_teste):
        if real != previsto:
            erros.append({"texto": texto, "real": "spam" if real == 1 else "ham",
                          "previsto": "spam" if previsto == 1 else "ham"})
    for e in erros:
        print(f"  real {e['real']:<4} | previsto {e['previsto']:<4} | {e['texto'][:100]!r}")
    print(f"Total de erros: {len(erros)} de {len(df_teste)}")

    print("\n=== Classificando mensagens novas ===")
    novas = []
    for texto in MENSAGENS_TESTE:
        classe = classify_review(texto, modelo, tokenizer, device, max_length=max_length)
        novas.append({"texto": texto, "classe": classe})
        print(f"  {classe:<9} <- {texto}")

    salvar_json({
        "device": str(device),
        "resposta_modelo_base": resposta_base,
        "antes": m_antes,
        "depois": resultados,
        "erros_teste": erros,
        "mensagens_novas": novas,
    }, "6_4_avaliacao.json")
    print("\nResultados salvos em:", PASTA_RESULTADOS / "6_4_avaliacao.json")
