import json
import os
import urllib.request
from functools import partial
from pathlib import Path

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


def escolher_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def download_and_load_file(file_path, url):
    if not os.path.exists(file_path):
        urllib.request.urlretrieve(url, file_path)

    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data


def format_input(entry):
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )

    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""

    return instruction_text + input_text


class InstructionDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data

        self.encoded_texts = []
        for entry in data:
            instruction_plus_input = format_input(entry)
            response_text = f"\n\n### Response:\n{entry['output']}"
            full_text = instruction_plus_input + response_text
            self.encoded_texts.append(
                tokenizer.encode(full_text)
            )

    def __getitem__(self, index):
        return self.encoded_texts[index]

    def __len__(self):
        return len(self.data)


def custom_collate_fn(
    batch,
    pad_token_id=50256,
    ignore_index=-100,
    allowed_max_length=None,
    device="cpu"
):
    batch_max_length = max(len(item)+1 for item in batch)

    inputs_lst, targets_lst = [], []

    for item in batch:
        new_item = item.copy()
        new_item += [pad_token_id]
        padded = new_item + [pad_token_id] * (batch_max_length - len(new_item))
        inputs = torch.tensor(padded[:-1])
        targets = torch.tensor(padded[1:])

        mask = targets == pad_token_id
        indices = torch.nonzero(mask).squeeze()
        if indices.numel() > 1:
            targets[indices[1:]] = ignore_index

        if allowed_max_length is not None:
            inputs = inputs[:allowed_max_length]
            targets = targets[:allowed_max_length]

        inputs_lst.append(inputs)
        targets_lst.append(targets)

    inputs_tensor = torch.stack(inputs_lst).to(device)
    targets_tensor = torch.stack(targets_lst).to(device)

    return inputs_tensor, targets_tensor


def carregar_instrucoes():
    PASTA_DADOS.mkdir(parents=True, exist_ok=True)
    file_path = PASTA_DADOS / "instruction-data.json"
    url = ("https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/"
           "ch07/01_main-chapter-code/instruction-data.json")
    data = download_and_load_file(file_path, url)

    train_portion = int(len(data) * 0.85)
    test_portion = int(len(data) * 0.1)

    train_data = data[:train_portion]
    test_data = data[train_portion:train_portion + test_portion]
    val_data = data[train_portion + test_portion:]
    return data, train_data, val_data, test_data


def criar_loaders_instrucoes(train_data, val_data, test_data, tokenizer, device, batch_size=8):
    customized_collate_fn = partial(custom_collate_fn, device=device, allowed_max_length=1024)

    torch.manual_seed(123)
    train_loader = DataLoader(InstructionDataset(train_data, tokenizer), batch_size=batch_size,
                              collate_fn=customized_collate_fn, shuffle=True,
                              drop_last=True, num_workers=0)
    val_loader = DataLoader(InstructionDataset(val_data, tokenizer), batch_size=batch_size,
                            collate_fn=customized_collate_fn, shuffle=False,
                            drop_last=False, num_workers=0)
    test_loader = DataLoader(InstructionDataset(test_data, tokenizer), batch_size=batch_size,
                             collate_fn=customized_collate_fn, shuffle=False,
                             drop_last=False, num_workers=0)
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    data, train_data, val_data, test_data = carregar_instrucoes()

    print("=== Conjunto de instrucoes ===")
    print("Exemplos:", len(data))
    print("Com campo 'input' preenchido:", sum(1 for e in data if e["input"]))
    print("Sem 'input' (so instrucao):", sum(1 for e in data if not e["input"]))
    print("\nExemplo 50:", data[50])

    print("\n=== Formato Alpaca (instrucao + entrada + resposta) ===")
    for i in [50, 999]:
        model_input = format_input(data[i])
        desired_response = f"\n\n### Response:\n{data[i]['output']}"
        print("-" * 60)
        print(model_input + desired_response)
    print("-" * 60)

    print("\n=== Divisao 85% / 10% / 5% ===")
    print("Treino:", len(train_data), "| Teste:", len(test_data), "| Validacao:", len(val_data))

    print("\n=== custom_collate_fn com um lote de brinquedo (exemplo do livro) ===")
    inputs_1 = [0, 1, 2, 3, 4]
    inputs_2 = [5, 6]
    inputs_3 = [7, 8, 9]
    batch = (inputs_1, inputs_2, inputs_3)
    inputs, targets = custom_collate_fn(batch)
    print("Entradas:\n", inputs)
    print("Alvos (padding extra vira -100 e nao entra na perda):\n", targets)
    toy_inputs, toy_targets = inputs.tolist(), targets.tolist()

    print("\nPor que -100: a cross_entropy ignora esse indice")
    logits = torch.tensor([[-1.0, 1.0], [-0.5, 1.5], [-0.5, 1.5]])
    perda_2 = torch.nn.functional.cross_entropy(logits[:2], torch.tensor([0, 1]))
    perda_3 = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, -100]))
    print(f"  perda com 2 alvos: {perda_2:.4f} | com um terceiro alvo -100: {perda_3:.4f}")

    tokenizer = tiktoken.get_encoding("gpt2")
    device = escolher_device()
    train_loader, val_loader, test_loader = criar_loaders_instrucoes(
        train_data, val_data, test_data, tokenizer, device)

    print("\n=== Lotes de treino (o tamanho muda de lote para lote) ===")
    tamanhos = []
    for inputs, targets in train_loader:
        tamanhos.append(inputs.shape[1])
    print("Primeiros 5 lotes:", [f"[8, {t}]" for t in tamanhos[:5]])
    print(f"Menor lote: {min(tamanhos)} tokens | maior: {max(tamanhos)} | media: {sum(tamanhos)/len(tamanhos):.1f}")
    print(f"{len(train_loader)} lotes de treino | {len(val_loader)} de validacao | {len(test_loader)} de teste")

    salvar_json({
        "exemplos": len(data),
        "com_input": sum(1 for e in data if e["input"]),
        "treino": len(train_data), "validacao": len(val_data), "teste": len(test_data),
        "exemplo_formatado": format_input(data[50]) + f"\n\n### Response:\n{data[50]['output']}",
        "collate_inputs": toy_inputs,
        "collate_targets": toy_targets,
        "perda_sem_ignore": perda_2.item(), "perda_com_ignore": perda_3.item(),
        "tamanho_lotes": {"min": min(tamanhos), "max": max(tamanhos),
                          "media": sum(tamanhos) / len(tamanhos)},
        "lotes": {"treino": len(train_loader), "validacao": len(val_loader), "teste": len(test_loader)},
    }, "7_1_dados_instrucoes.json")
    print("\nResultados salvos em:", PASTA_RESULTADOS / "7_1_dados_instrucoes.json")
