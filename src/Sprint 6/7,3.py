import json
import re
import sys
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
PASTA_SPRINT = Path(__file__).resolve().parent
PASTA_DADOS = BASE_DIR / "data" / "sprint6"
PASTA_RESULTADOS = BASE_DIR / "relatório" / "Sprint 6" / "resultados"


def salvar_json(dados, nome):
    PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    with open(PASTA_RESULTADOS / nome, "w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False, indent=2)


def format_input(entry):
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )

    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""

    return instruction_text + input_text


def palavras(texto):
    return re.findall(r"[a-z0-9]+", texto.lower())


def f1_palavras(resposta, esperado):
    r, e = palavras(resposta), palavras(esperado)
    if not r or not e:
        return 0.0
    comuns = sum(min(r.count(w), e.count(w)) for w in set(r))
    if comuns == 0:
        return 0.0
    precisao, revocacao = comuns / len(r), comuns / len(e)
    return 2 * precisao * revocacao / (precisao + revocacao)


def rouge_l(resposta, esperado):
    r, e = palavras(resposta), palavras(esperado)
    if not r or not e:
        return 0.0
    tabela = [[0] * (len(e) + 1) for _ in range(len(r) + 1)]
    for i in range(1, len(r) + 1):
        for j in range(1, len(e) + 1):
            if r[i - 1] == e[j - 1]:
                tabela[i][j] = tabela[i - 1][j - 1] + 1
            else:
                tabela[i][j] = max(tabela[i - 1][j], tabela[i][j - 1])
    lcs = tabela[-1][-1]
    if lcs == 0:
        return 0.0
    p, rv = lcs / len(r), lcs / len(e)
    return 2 * p * rv / (p + rv)


def query_model(prompt, model="llama3", url="http://localhost:11434/api/chat"):
    data = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "options": {"seed": 123, "temperature": 0, "num_ctx": 2048},
    }
    requisicao = urllib.request.Request(url, data=json.dumps(data).encode("utf-8"),
                                        headers={"Content-Type": "application/json"}, method="POST")
    response_data = ""
    with urllib.request.urlopen(requisicao, timeout=120) as r:
        for linha in r:
            linha = linha.decode("utf-8").strip()
            if linha:
                response_json = json.loads(linha)
                if "message" in response_json:
                    response_data += response_json["message"]["content"]
    return response_data


def ollama_disponivel(modelo="llama3"):
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3) as r:
            modelos = [m["name"] for m in json.loads(r.read())["models"]]
        return any(m.startswith(modelo) for m in modelos)
    except Exception:
        return False


def generate_model_scores(json_data, json_key, model="llama3"):
    scores = []
    for entry in json_data:
        if entry[json_key] == "":
            scores.append(0)
            continue
        prompt = (
            f"Given the input `{format_input(entry)}` "
            f"and correct output `{entry['output']}`, "
            f"score the model response `{entry[json_key]}`"
            f" on a scale from 0 to 100, where 100 is the best score. "
            f"Respond with the integer number only."
        )
        score = query_model(prompt, model)
        try:
            scores.append(int(score))
        except ValueError:
            print(f"Nao foi possivel converter a nota: {score}")
    return scores


def media(valores):
    return sum(valores) / len(valores) if valores else 0.0


if __name__ == "__main__":
    caminho = PASTA_RESULTADOS / "7_2_respostas.json"
    if not caminho.exists():
        print("Respostas nao encontradas. Rode primeiro o 7,2.py.")
        sys.exit(1)
    with open(caminho, encoding="utf-8") as f:
        test_data = json.load(f)
    print("Respostas avaliadas:", len(test_data))

    resumo = {}
    for chave, nome in [("model_response_base", "ANTES (GPT-2 pre-treinado)"),
                        ("model_response", "DEPOIS (fine-tuning de instrucoes)")]:
        f1s = [f1_palavras(e[chave], e["output"]) for e in test_data]
        rouges = [rouge_l(e[chave], e["output"]) for e in test_data]
        exatas = [e[chave].strip() == e["output"].strip() for e in test_data]
        vazias = [e[chave].strip() == "" for e in test_data]
        tamanhos = [len(palavras(e[chave])) for e in test_data]
        for e, f1, rl in zip(test_data, f1s, rouges):
            e[f"f1_{chave}"] = f1
            e[f"rougeL_{chave}"] = rl
        resumo[chave] = {
            "f1_palavras": media(f1s), "rouge_l": media(rouges),
            "respostas_exatas": sum(exatas), "respostas_vazias": sum(vazias),
            "palavras_por_resposta": media(tamanhos),
        }
        print(f"\n=== {nome} ===")
        print(f"  F1 de palavras (media):  {100 * media(f1s):.1f}")
        print(f"  ROUGE-L (media):         {100 * media(rouges):.1f}")
        print(f"  Respostas identicas:     {sum(exatas)} de {len(test_data)}")
        print(f"  Respostas vazias:        {sum(vazias)}")
        print(f"  Palavras por resposta:   {media(tamanhos):.1f} "
              f"(esperado: {media([len(palavras(e['output'])) for e in test_data]):.1f})")

    ordenados = sorted(test_data, key=lambda e: e["rougeL_model_response"])
    print("\n=== As 3 piores respostas depois do fine-tuning (menor ROUGE-L) ===")
    for e in ordenados[:3]:
        print(f"- {e['instruction']} {e['input']}".strip())
        print(f"  esperado: {e['output']!r}")
        print(f"  modelo:   {e['model_response']!r}")
    print("\n=== As 3 melhores ===")
    for e in ordenados[-3:]:
        print(f"- {e['instruction']} {e['input']}".strip())
        print(f"  esperado: {e['output']!r}")
        print(f"  modelo:   {e['model_response']!r}")

    notas = None
    if ollama_disponivel("llama3"):
        print("\n=== Avaliacao com o Llama 3 pelo Ollama (como no livro) ===")
        notas = {}
        for chave, nome in [("model_response_base", "antes"), ("model_response", "depois")]:
            scores = generate_model_scores(test_data, chave)
            notas[nome] = {"media": media(scores), "quantidade": len(scores), "notas": scores}
            print(f"  Nota media {nome}: {media(scores):.2f} ({len(scores)} de {len(test_data)} respostas)")
    else:
        print("\nOllama com o modelo llama3 nao encontrado: avaliacao por LLM pulada.")
        print("Para usar: instale o Ollama (ollama.com), rode 'ollama pull llama3' e execute este script de novo.")

    salvar_json({
        "respostas": len(test_data),
        "resumo": resumo,
        "ollama_llama3": notas,
        "piores": [{k: e[k] for k in ("instruction", "input", "output", "model_response")} for e in ordenados[:3]],
        "melhores": [{k: e[k] for k in ("instruction", "input", "output", "model_response")} for e in ordenados[-3:]],
    }, "7_3_avaliacao_respostas.json")
    print("\nResultados salvos em:", PASTA_RESULTADOS / "7_3_avaliacao_respostas.json")
