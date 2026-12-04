"""Turn known failures into messages for the reader, in Portuguese, with the fix."""

import re

import anthropic
import httpx
import ollama

from lusiadas.config import INDEX_COMMAND, Config


class IndexNotFoundError(Exception):
    """The poem has not been indexed yet (or the index is incomplete)."""


class MissingApiKeyError(Exception):
    """Claude was chosen but ANTHROPIC_API_KEY is not set in the environment."""


class ModelRefusalError(Exception):
    """The model declined to answer (Anthropic stop_reason "refusal")."""


_MODEL_NAME = re.compile(r"model ['\"]([^'\"]+)['\"]")


def user_message(error: Exception, config: Config) -> str:
    if isinstance(error, IndexNotFoundError):
        return (
            "O poema ainda não foi indexado (ou a indexação ficou incompleta). "
            f"Corra no terminal, na pasta do projeto: `{INDEX_COMMAND}` "
            "e depois volte a abrir a aplicação."
        )
    if isinstance(error, MissingApiKeyError):
        return (
            "Para usar o Claude é preciso uma chave da API da Anthropic, e a variável "
            "`ANTHROPIC_API_KEY` não está definida. Copie o ficheiro `.env.example` para `.env`, "
            "preencha `ANTHROPIC_API_KEY` com a sua chave e reinicie a aplicação. "
            "Sem chave, escolha o Ollama (modelo local, grátis)."
        )
    if isinstance(error, ModelRefusalError):
        return (
            "O modelo recusou responder a esta pergunta. "
            "Experimente reformulá-la ou escolher o outro modelo."
        )
    if isinstance(error, anthropic.AuthenticationError):
        return (
            "A chave da Anthropic é inválida ou foi revogada. Confirme o valor de "
            "`ANTHROPIC_API_KEY` no ficheiro `.env` e reinicie a aplicação."
        )
    if isinstance(error, anthropic.PermissionDeniedError) or (
        isinstance(error, anthropic.APIStatusError) and error.status_code == 402
    ):
        return (
            "A chave da Anthropic não tem permissão ou crédito para usar o modelo "
            f"`{config.claude_model}`. Verifique a sua conta na consola da Anthropic."
        )
    if isinstance(error, anthropic.NotFoundError):
        return (
            f"O modelo `{config.claude_model}` não existe na API da Anthropic. "
            "Corrija `CLAUDE_MODEL` no ficheiro `.env`."
        )
    if isinstance(error, (anthropic.RateLimitError, anthropic.InternalServerError)):
        return "A API da Anthropic está sobrecarregada de momento. Tente de novo daqui a pouco."
    if isinstance(error, anthropic.APIConnectionError):
        return (
            "Não foi possível contactar a API da Anthropic. "
            "Verifique a ligação à internet e tente de novo."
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
