import json
import os
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import tiktoken

BASE_DIR = Path(__file__).resolve().parents[2]
PASTA_SPRINT = Path(__file__).resolve().parent
PASTA_DADOS = BASE_DIR / "data" / "sprint6"
PASTA_RESULTADOS = BASE_DIR / "relatório" / "Sprint 6" / "resultados"


def salvar_json(dados, nome):
    PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    with open(PASTA_RESULTADOS / nome, "w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False, indent=2)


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


if __name__ == "__main__":
    df, balanced_df, train_df, validation_df, test_df = preparar_dados_spam()

    print("\n=== Base SMS Spam Collection ===")
    print("Mensagens:", len(df))
    print(df["Label"].value_counts().to_string())
    print("\nExemplos:")
    for rotulo in ["ham", "spam"]:
        print(f"  [{rotulo}]", df[df["Label"] == rotulo]["Text"].iloc[0])

    print("\n=== Base balanceada (mesmo numero de ham e spam) ===")
    print(balanced_df["Label"].value_counts().rename({0: "ham (0)", 1: "spam (1)"}).to_string())

    print("\n=== Divisao 70% / 10% / 20% ===")
    print("Treino:", len(train_df), "| Validacao:", len(validation_df), "| Teste:", len(test_df))

    tokenizer = tiktoken.get_encoding("gpt2")
    print("\nToken de padding (<|endoftext|>):", tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"}))

    train_loader, val_loader, test_loader, train_dataset = criar_loaders_spam(tokenizer)

    tamanhos = [len(tokenizer.encode(t)) for t in train_df["Text"]]
    print("\n=== Tokenizacao e padding ===")
    print("Maior mensagem de treino:", train_dataset.max_length, "tokens")
    print(f"Media de tokens por mensagem: {sum(tamanhos) / len(tamanhos):.1f}")
    exemplo = train_dataset.encoded_texts[0]
    n_pad = exemplo.count(50256)
    print(f"Exemplo 0: {len(exemplo)} tokens, sendo {n_pad} de padding")
    print("  Primeiros 10 IDs:", exemplo[:10], "| ultimos 5:", exemplo[-5:])

    print("\n=== Lotes ===")
    for input_batch, target_batch in train_loader:
        pass
    print("Shape de entrada:", input_batch.shape)
    print("Shape dos rotulos:", target_batch.shape, "| rotulos:", target_batch.tolist())
    print(f"{len(train_loader)} lotes de treino | {len(val_loader)} de validacao | {len(test_loader)} de teste")

    salvar_json({
        "mensagens": len(df),
        "contagem_original": df["Label"].value_counts().to_dict(),
        "balanceada": int(len(balanced_df)),
        "treino": len(train_df),
        "validacao": len(validation_df),
        "teste": len(test_df),
        "max_length": train_dataset.max_length,
        "media_tokens": sum(tamanhos) / len(tamanhos),
        "lotes": {"treino": len(train_loader), "validacao": len(val_loader), "teste": len(test_loader)},
        "shape_entrada": list(input_batch.shape),
    }, "6_2_dados_spam.json")
    print("\nResultados salvos em:", PASTA_RESULTADOS / "6_2_dados_spam.json")
