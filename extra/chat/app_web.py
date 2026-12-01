import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from modelo import carregar_modelo, responder

PORTA = 8000

PAGINA = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Chat GPT-2 124M</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: Arial, sans-serif; background: #f4f4f5; color: #1f1f1f; height: 100vh; display: flex; flex-direction: column; }
  header { padding: 14px 20px; background: #fff; border-bottom: 1px solid #ddd; }
  header h1 { margin: 0; font-size: 17px; }
  header p { margin: 4px 0 0; font-size: 13px; color: #666; }
  #conversa { flex: 1; overflow-y: auto; padding: 20px; display: flex; flex-direction: column; gap: 12px; max-width: 820px; width: 100%; margin: 0 auto; }
  .msg { padding: 10px 14px; border-radius: 12px; max-width: 80%; white-space: pre-wrap; line-height: 1.45; font-size: 15px; }
  .voce { align-self: flex-end; background: #1f3a5f; color: #fff; }
  .modelo { align-self: flex-start; background: #fff; border: 1px solid #ddd; }
  .info { align-self: center; color: #666; font-size: 13px; text-align: center; max-width: 90%; }
  form { background: #fff; border-top: 1px solid #ddd; padding: 12px 20px; }
  .linha { max-width: 820px; margin: 0 auto; display: flex; flex-direction: column; gap: 8px; }
  textarea { width: 100%; resize: none; padding: 10px; font: inherit; font-size: 15px; border: 1px solid #ccc; border-radius: 8px; }
  #entrada { display: none; }
  .botoes { display: flex; justify-content: space-between; align-items: center; font-size: 13px; }
  button { background: #1f3a5f; color: #fff; border: 0; border-radius: 8px; padding: 9px 18px; font-size: 14px; cursor: pointer; }
  button:disabled { background: #999; cursor: default; }
  label { color: #444; cursor: pointer; }
</style>
</head>
<body>
<header>
  <h1>Chat com o nosso GPT-2 124M</h1>
  <p>Modelo ajustado para seguir instruções no Capítulo 7 (Sprint 6). Escreva em inglês. Ele não lembra das mensagens anteriores.</p>
</header>
<div id="conversa">
  <div class="info">Exemplos: <i>What is the opposite of 'fast'?</i> · <i>Name a synonym for 'happy'.</i> ·
  <i>Rewrite the sentence in passive voice.</i> + texto de entrada <i>The chef cooks the meal.</i></div>
</div>
<form id="form">
  <div class="linha">
    <textarea id="instrucao" rows="2" placeholder="Instrução (Enter envia, Shift+Enter quebra linha)"></textarea>
    <textarea id="entrada" rows="2" placeholder="Texto de entrada (opcional)"></textarea>
    <div class="botoes">
      <label><input type="checkbox" id="usarEntrada"> incluir texto de entrada</label>
      <button id="enviar" type="submit">Enviar</button>
    </div>
  </div>
</form>
<script>
const conversa = document.getElementById("conversa");
const instrucao = document.getElementById("instrucao");
const entrada = document.getElementById("entrada");
const usarEntrada = document.getElementById("usarEntrada");
const enviar = document.getElementById("enviar");

usarEntrada.addEventListener("change", () => { entrada.style.display = usarEntrada.checked ? "block" : "none"; });

function adicionar(texto, classe) {
  const div = document.createElement("div");
  div.className = "msg " + classe;
  div.textContent = texto;
  conversa.appendChild(div);
  conversa.scrollTop = conversa.scrollHeight;
  return div;
}

instrucao.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); document.getElementById("form").requestSubmit(); }
});

document.getElementById("form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const texto = instrucao.value.trim();
  const extra = usarEntrada.checked ? entrada.value.trim() : "";
  if (!texto) return;
  adicionar(extra ? texto + "\\n\\n" + extra : texto, "voce");
  instrucao.value = ""; entrada.value = "";
  enviar.disabled = true;
  const pensando = adicionar("gerando...", "modelo");
  try {
    const r = await fetch("/responder", { method: "POST", headers: { "Content-Type": "application/json" },
                                          body: JSON.stringify({ instrucao: texto, entrada: extra }) });
    const dados = await r.json();
    pensando.textContent = dados.resposta || "(o modelo não gerou resposta)";
  } catch (err) {
    pensando.textContent = "Erro ao falar com o servidor. Ele ainda está rodando no terminal?";
  }
  enviar.disabled = false;
  instrucao.focus();
});
</script>
</body>
</html>
"""

modelo, cfg, device, tokenizer = carregar_modelo()
trava = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def _enviar(self, codigo, corpo, tipo):
        dados = corpo.encode("utf-8")
        self.send_response(codigo)
        self.send_header("Content-Type", tipo + "; charset=utf-8")
        self.send_header("Content-Length", str(len(dados)))
        self.end_headers()
        self.wfile.write(dados)

    def do_GET(self):
        if self.path == "/":
            self._enviar(200, PAGINA, "text/html")
        else:
            self._enviar(404, "nao encontrado", "text/plain")

    def do_POST(self):
        if self.path != "/responder":
            self._enviar(404, "nao encontrado", "text/plain")
            return
        pedido = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        with trava:
            texto = responder(modelo, cfg, device, tokenizer,
                              pedido.get("instrucao", "").strip(), pedido.get("entrada", "").strip())
        self._enviar(200, json.dumps({"resposta": texto}, ensure_ascii=False), "application/json")

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    servidor = ThreadingHTTPServer(("127.0.0.1", PORTA), Handler)
    endereco = f"http://localhost:{PORTA}"
    print("Device:", device)
    print("Chat aberto em", endereco, "(Ctrl + C para encerrar)")
    webbrowser.open(endereco)
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nEncerrado.")
