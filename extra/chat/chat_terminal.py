from modelo import carregar_modelo, responder

if __name__ == "__main__":
    modelo, cfg, device, tokenizer = carregar_modelo()
    print("Device:", device)
    print("Escreva uma instrucao em ingles. Para incluir um texto de entrada, termine a instrucao com ' || ' e o texto.")
    print("Exemplo: Rewrite the sentence in passive voice. || The chef cooks the meal.")
    print("Digite 'sair' para encerrar.\n")
    while True:
        try:
            pergunta = input("Voce: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if pergunta.lower() in ("sair", "exit", "quit"):
            break
        if not pergunta:
            continue
        instrucao, _, entrada = pergunta.partition("||")
        print("Modelo:", responder(modelo, cfg, device, tokenizer, instrucao.strip(), entrada.strip()), "\n")
