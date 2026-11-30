import json
import os
import time
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import tiktoken
import matplotlib.pyplot as plt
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


def calc_accuracy_loader(data_loader, model, device, num_batches=None, trainable_token_pos=-1):
    model.eval()
    correct_predictions, num_examples = 0, 0

    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            input_batch, target_batch = input_batch.to(device), target_batch.to(device)

            with torch.no_grad():
                logits = model(input_batch)[:, trainable_token_pos, :]
            predicted_labels = torch.argmax(logits, dim=-1)

            num_examples += predicted_labels.shape[0]
            correct_predictions += (predicted_labels == target_batch).sum().item()
        else:
            break
    return correct_predictions / num_examples


def calc_loss_batch(input_batch, target_batch, model, device, trainable_token_pos=-1):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)[:, trainable_token_pos, :]
    loss = torch.nn.functional.cross_entropy(logits, target_batch)
    return loss


def calc_loss_loader(data_loader, model, device, num_batches=None, trainable_token_pos=-1):
    total_loss = 0.
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device, trainable_token_pos)
            total_loss += loss.item()
        else:
            break
    return total_loss / num_batches


def evaluate_model(model, train_loader, val_loader, device, eval_iter, trainable_token_pos=-1):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, eval_iter, trainable_token_pos)
        val_loss = calc_loss_loader(val_loader, model, device, eval_iter, trainable_token_pos)
    model.train()
    return train_loss, val_loss


def train_classifier_simple(model, train_loader, val_loader, optimizer, device, num_epochs,
                            eval_freq, eval_iter, trainable_token_pos=-1):
    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    examples_seen, global_step = 0, -1

    for epoch in range(num_epochs):
        model.train()

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device, trainable_token_pos)
            loss.backward()
            optimizer.step()
            examples_seen += input_batch.shape[0]
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter, trainable_token_pos)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        train_accuracy = calc_accuracy_loader(train_loader, model, device, eval_iter, trainable_token_pos)
        val_accuracy = calc_accuracy_loader(val_loader, model, device, eval_iter, trainable_token_pos)
        print(f"Training accuracy: {train_accuracy*100:.2f}% | ", end="")
        print(f"Validation accuracy: {val_accuracy*100:.2f}%")
        train_accs.append(train_accuracy)
        val_accs.append(val_accuracy)

    return train_losses, val_losses, train_accs, val_accs, examples_seen


def plot_values(epochs_seen, examples_seen, train_values, val_values, caminho, label="perda"):
    fig, ax1 = plt.subplots(figsize=(5, 3))

    ax1.plot(epochs_seen, train_values, label=f"{label.capitalize()} de treino")
    ax1.plot(epochs_seen, val_values, linestyle="-.", label=f"{label.capitalize()} de validação")
    ax1.set_xlabel("Épocas")
    ax1.set_ylabel(label.capitalize())
    ax1.legend()

    ax2 = ax1.twiny()
    ax2.plot(examples_seen, train_values, alpha=0)
    ax2.set_xlabel("Exemplos vistos")

    fig.tight_layout()
    plt.savefig(caminho, dpi=150)
    plt.close(fig)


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


def contar_parametros(model):
    total = sum(p.numel() for p in model.parameters())
    treinaveis = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, treinaveis


CONFIG_FINETUNE = {
    "modelo": "gpt2-small (124M)",
    "camadas_treinaveis": "last_block",
    "learning_rate": 5e-5,
    "weight_decay": 0.1,
    "num_epochs": 5,
    "batch_size": 8,
    "eval_freq": 50,
    "eval_iter": 5,
    "pesos": "pretrained",
    "trainable_token_pos": -1,
}


def treinar_classificador(config, device, tokenizer):
    train_loader, val_loader, test_loader, train_dataset = criar_loaders_spam(
        tokenizer, config["batch_size"])

    if config["pesos"] == "pretrained":
        modelo, cfg = carregar_gpt2(config["modelo"])
    else:
        cfg = BASE_CONFIG.copy()
        cfg.update(model_configs[config["modelo"]])
        torch.manual_seed(123)
        modelo = GPTModel(cfg)
    assert train_dataset.max_length <= cfg["context_length"]

    preparar_classificador(modelo, cfg["emb_dim"], config["camadas_treinaveis"])
    modelo.to(device)
    total, treinaveis = contar_parametros(modelo)
    pos = config["trainable_token_pos"]

    torch.manual_seed(123)
    acc_antes = {
        "treino": calc_accuracy_loader(train_loader, modelo, device, 10, pos),
        "validacao": calc_accuracy_loader(val_loader, modelo, device, 10, pos),
        "teste": calc_accuracy_loader(test_loader, modelo, device, 10, pos),
    }

    inicio = time.perf_counter()
    torch.manual_seed(123)
    optimizer = torch.optim.AdamW(modelo.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    train_losses, val_losses, train_accs, val_accs, examples_seen = train_classifier_simple(
        modelo, train_loader, val_loader, optimizer, device,
        num_epochs=config["num_epochs"], eval_freq=config["eval_freq"],
        eval_iter=config["eval_iter"], trainable_token_pos=pos,
    )
    tempo = time.perf_counter() - inicio

    acc_depois = {
        "treino": calc_accuracy_loader(train_loader, modelo, device, None, pos),
        "validacao": calc_accuracy_loader(val_loader, modelo, device, None, pos),
        "teste": calc_accuracy_loader(test_loader, modelo, device, None, pos),
    }

    return {
        "modelo": modelo, "cfg": cfg,
        "parametros_total": total, "parametros_treinaveis": treinaveis,
        "acc_antes": acc_antes, "acc_depois": acc_depois,
        "train_losses": train_losses, "val_losses": val_losses,
        "train_accs": train_accs, "val_accs": val_accs,
        "examples_seen": examples_seen, "tempo_s": tempo,
    }


if __name__ == "__main__":
    device = escolher_device()
    print("Device:", device)
    tokenizer = tiktoken.get_encoding("gpt2")
    if not (PASTA_DADOS / "train.csv").exists():
        preparar_dados_spam()

    print("Configuracao do fine-tuning:", CONFIG_FINETUNE)
    r = treinar_classificador(CONFIG_FINETUNE, device, tokenizer)

    print(f"\nParametros do modelo: {r['parametros_total']:,}")
    print(f"Parametros treinaveis: {r['parametros_treinaveis']:,} "
          f"({100 * r['parametros_treinaveis'] / r['parametros_total']:.1f}%)")
    print("Camadas treinaveis: ultimo bloco Transformer, final_norm e a nova cabeca de 2 classes")

    print("\nAcuracia ANTES do fine-tuning (10 lotes):")
    for k, v in r["acc_antes"].items():
        print(f"  {k}: {v * 100:.2f}%")
    print("Acuracia DEPOIS do fine-tuning (conjuntos inteiros):")
    for k, v in r["acc_depois"].items():
        print(f"  {k}: {v * 100:.2f}%")
    print(f"Tempo de treino: {r['tempo_s'] / 60:.2f} minutos")

    PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    n_ep = CONFIG_FINETUNE["num_epochs"]
    epochs_tensor = torch.linspace(0, n_ep, len(r["train_losses"]))
    examples_tensor = torch.linspace(0, r["examples_seen"], len(r["train_losses"]))
    plot_values(epochs_tensor, examples_tensor, r["train_losses"], r["val_losses"],
                PASTA_RESULTADOS / "6_3_perdas.png", label="perda")
    epochs_tensor = torch.linspace(0, n_ep, len(r["train_accs"]))
    examples_tensor = torch.linspace(0, r["examples_seen"], len(r["train_accs"]))
    plot_values(epochs_tensor, examples_tensor, r["train_accs"], r["val_accs"],
                PASTA_RESULTADOS / "6_3_acuracia.png", label="acurácia")

    caminho = PASTA_SPRINT / "review_classifier.pth"
    torch.save({"model_state_dict": r["modelo"].state_dict(), "cfg": r["cfg"],
                "config_finetune": CONFIG_FINETUNE}, caminho)
    print("Modelo salvo em:", caminho)

    salvar_json({
        "device": str(device),
        "config_finetune": CONFIG_FINETUNE,
        "parametros_total": r["parametros_total"],
        "parametros_treinaveis": r["parametros_treinaveis"],
        "acc_antes": r["acc_antes"],
        "acc_depois": r["acc_depois"],
        "train_losses": r["train_losses"], "val_losses": r["val_losses"],
        "train_accs": r["train_accs"], "val_accs": r["val_accs"],
        "tempo_s": r["tempo_s"],
    }, "6_3_finetuning.json")
    print("Resultados salvos em:", PASTA_RESULTADOS / "6_3_finetuning.json")
