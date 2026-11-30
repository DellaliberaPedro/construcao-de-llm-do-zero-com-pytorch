"""
Sprint 6 - Experimentos de fine-tuning para classificacao.

Reproduz linhas da tabela de experimentos do repositorio do livro
(ch06/02_bonus_additional-experiments/README.md), sempre com o gpt2-small (124M),
5 epocas, AdamW (lr 5e-5, weight decay 0,1) e lotes de 8, mudando um item por vez:
quais camadas ficam treinaveis, qual token e usado para classificar e se os pesos
sao pre-treinados ou aleatorios.

Reaproveita a funcao treinar_classificador() do "6,3.py", carregado com importlib
(mesmo esquema do Experimentos.py das Sprints 4 e 5).

Uso (na raiz do repositorio, depois de rodar o 6,2.py):
    python "src/Sprint 6/Experimentos.py"

Cada experimento salva um JSON em relatório/Sprint 6/resultados/experimentos/ e e
pulado se o JSON ja existir.
"""

import gc
import importlib.util
import json
from pathlib import Path

import torch
import tiktoken
import matplotlib.pyplot as plt


def carregar(arquivo, nome_modulo):
    """Carrega um .py pelo caminho, contornando a virgula no nome do arquivo."""
    caminho = Path(__file__).resolve().parent / arquivo
    spec = importlib.util.spec_from_file_location(nome_modulo, caminho)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


ft = carregar("6,3.py", "sprint6_finetuning")
PASTA = ft.PASTA_RESULTADOS / "experimentos"

# (numero da linha na tabela do livro, nome, mudancas em relacao ao CONFIG_FINETUNE,
#  acuracias de referencia do livro em treino / validacao / teste)
EXPERIMENTOS = [
    (1, "base: ultimo bloco, ultimo token", {}, (96.63, 99.33, 95.00)),
    (2, "primeiro token", {"trainable_token_pos": 0}, (78.46, 80.54, 75.00)),
    (3, "so a cabeca de saida", {"camadas_treinaveis": "last_layer"}, (78.65, 79.87, 72.00)),
    (4, "ultimos dois blocos", {"camadas_treinaveis": "last_two_blocks"}, (98.85, 98.66, 98.33)),
    (5, "todas as camadas", {"camadas_treinaveis": "all"}, (99.62, 96.64, 96.67)),
    (10, "pesos aleatorios, todas as camadas",
     {"pesos": "random", "camadas_treinaveis": "all"}, (100.00, 96.64, 93.67)),
]


def rodar(numero, nome, mudancas, referencia, device, tokenizer):
    arquivo = PASTA / f"exp{numero:02d}.json"
    if arquivo.exists():
        print(f"[{numero}] {nome}: ja existe, pulando")
        with open(arquivo, encoding="utf-8") as f:
            return json.load(f)

    config = {**ft.CONFIG_FINETUNE, **mudancas}
    print("\n" + "=" * 72)
    print(f"[{numero}] {nome}")
    print("Configuracao:", config)
    print("=" * 72)

    r = ft.treinar_classificador(config, device, tokenizer)
    dados = {
        "numero": numero,
        "nome": nome,
        "device": str(device),
        "config": config,
        "parametros_total": r["parametros_total"],
        "parametros_treinaveis": r["parametros_treinaveis"],
        "acc_antes": r["acc_antes"],
        "acc_depois": r["acc_depois"],
        "train_losses": r["train_losses"], "val_losses": r["val_losses"],
        "train_accs": r["train_accs"], "val_accs": r["val_accs"],
        "tempo_s": r["tempo_s"],
        "referencia_livro": {"treino": referencia[0], "validacao": referencia[1], "teste": referencia[2]},
    }
    PASTA.mkdir(parents=True, exist_ok=True)
    with open(arquivo, "w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False, indent=2)

    del r
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dados


if __name__ == "__main__":
    device = ft.escolher_device()
    print("Device:", device)
    tokenizer = tiktoken.get_encoding("gpt2")
    if not (ft.PASTA_DADOS / "train.csv").exists():
        ft.preparar_dados_spam()

    resultados = [rodar(n, nome, m, ref, device, tokenizer) for n, nome, m, ref in EXPERIMENTOS]

    print("\n--- Resumo (acuracias em %, nossas / livro) ---")
    print(f"{'#':>3} {'Experimento':<36}{'Treinaveis':>13}{'Treino':>14}{'Validacao':>14}"
          f"{'Teste':>14}{'Tempo':>8}")
    for d in resultados:
        a, ref = d["acc_depois"], d["referencia_livro"]
        print(f"{d['numero']:>3} {d['nome']:<36}{d['parametros_treinaveis']:>13,}"
              f"{100 * a['treino']:>7.2f}/{ref['treino']:<6.2f}"
              f"{100 * a['validacao']:>7.2f}/{ref['validacao']:<6.2f}"
              f"{100 * a['teste']:>7.2f}/{ref['teste']:<6.2f}"
              f"{d['tempo_s'] / 60:>6.2f}m")

    fig, ax = plt.subplots(figsize=(8, 3.6))
    nomes = [f"{d['numero']}. {d['nome']}" for d in resultados]
    x = range(len(resultados))
    ax.bar([i - 0.2 for i in x], [100 * d["acc_depois"]["teste"] for d in resultados], 0.4,
           label="Nosso resultado")
    ax.bar([i + 0.2 for i in x], [d["referencia_livro"]["teste"] for d in resultados], 0.4,
           label="Livro (A100)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(nomes, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Acurácia de teste (%)")
    ax.set_ylim(50, 100)
    ax.legend()
    fig.tight_layout()
    PASTA.mkdir(parents=True, exist_ok=True)
    plt.savefig(PASTA / "experimentos_classificacao.png", dpi=150)
    plt.close(fig)
    print("\nGrafico salvo em:", PASTA / "experimentos_classificacao.png")
