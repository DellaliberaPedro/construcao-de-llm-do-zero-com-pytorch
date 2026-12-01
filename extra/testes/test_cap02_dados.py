def test_tokenizador_ida_e_volta(tokenizer):
    texto = "Hello, do you like tea? <|endoftext|> In the sunlit terraces"
    ids = tokenizer.encode(texto, allowed_special={"<|endoftext|>"})
    assert tokenizer.decode(ids) == texto
    assert 50256 in ids


def test_alvo_e_a_entrada_deslocada_em_um(s51, tokenizer):
    texto = "In the heart of the city stood the old library, a relic from a bygone era. " * 5
    dataset = s51.GPTDatasetV1(texto, tokenizer, max_length=8, stride=8)
    x, y = dataset[0]
    assert x.shape == y.shape == (8,)
    assert x[1:].tolist() == y[:-1].tolist()


def test_quantidade_de_amostras(s51, tokenizer):
    texto = open(s51.BASE_DIR / "data" / "the-verdict.txt", encoding="utf-8").read()
    n = len(tokenizer.encode(texto))
    for contexto in (4, 64, 256):
        dataset = s51.GPTDatasetV1(texto, tokenizer, max_length=contexto, stride=1)
        assert len(dataset) == n - contexto


def test_lote_do_dataloader(s51):
    texto = open(s51.BASE_DIR / "data" / "the-verdict.txt", encoding="utf-8").read()
    loader = s51.create_dataloader_v1(texto, batch_size=8, max_length=4, stride=4, shuffle=False)
    x, y = next(iter(loader))
    assert x.shape == y.shape == (8, 4)
