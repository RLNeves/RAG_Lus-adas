"""Turn known failures into messages for the reader, in Portuguese, with the fix."""

import re

import httpx
import ollama

from lusiadas.config import INDEX_COMMAND, Config


class IndexNotFoundError(Exception):
    """The poem has not been indexed yet (or the index is incomplete)."""


_MODEL_NAME = re.compile(r"model ['\"]([^'\"]+)['\"]")


def user_message(error: Exception, config: Config) -> str:
    if isinstance(error, IndexNotFoundError):
        return (
            "O poema ainda não foi indexado (ou a indexação ficou incompleta). "
            f"Corra no terminal, na pasta do projeto: `{INDEX_COMMAND}` "
            "e depois volte a abrir a aplicação."
        )
    if isinstance(error, ollama.ResponseError) and error.status_code == 404:
        match = _MODEL_NAME.search(str(error))
        model = match.group(1) if match else config.ollama_model
        return (
            f"O modelo `{model}` não está instalado no Ollama. "
            f"Descarregue-o com: `ollama pull {model}`"
        )
    if isinstance(error, httpx.TimeoutException):
        return (
            "O modelo local demorou demasiado a responder. "
            "Tente de novo daqui a pouco (o Ollama pode estar ocupado com outro pedido)."
        )
    if isinstance(error, ConnectionError):
        return (
            f"O Ollama não está a correr (ou não responde em {config.ollama_base_url}). "
            "Abra a aplicação Ollama ou corra `ollama serve` e tente de novo."
        )
    return f"Ocorreu um erro inesperado: {error}"
