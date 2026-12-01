import importlib.util
from functools import lru_cache
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=None)
def script(sprint, nome):
    caminho = RAIZ / "src" / f"Sprint {sprint}" / f"{nome}.py"
    spec = importlib.util.spec_from_file_location(f"sprint{sprint}_{nome.replace(',', '_')}", caminho)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo
