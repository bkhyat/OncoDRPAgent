"""
Dynamic LLM Service for Multi-Agent Drug Response Framework.
Configured via config.yaml, .env, or runtime arguments.
Supports:
1. Google Gemini API (via gemini_api_key in config.yaml / .env / arg)
2. Local Ollama server (default fallback: lightweight Llama model)
3. Verbose terminal logging of prompts and agent responses when verbose=True.
"""

import os
import json
import logging
from typing import Optional, List, Any, Dict
import requests

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatResult, ChatGeneration
from langchain_core.callbacks import BaseCallbackHandler

try:
    from config import get_config
    _config = get_config()
except Exception:
    _config = None

logger = logging.getLogger(__name__)


class VerboseTerminalCallback(BaseCallbackHandler):
    """
    Terminal logging callback for LLM calls.
    When verbose mode is active (verbose=True), prints full prompts
    and agent/model responses directly to the terminal.
    """

    def __init__(self, provider: str = "LLM", model: str = ""):
        super().__init__()
        self.provider = provider
        self.model = model

    def on_chat_model_start(
        self,
        serialized: Dict[str, Any],
        messages: List[List[BaseMessage]],
        **kwargs: Any
    ) -> None:
        model_name = self.model or serialized.get("name") or serialized.get("id", ["ChatModel"])[-1]
        print("\n" + "=" * 80)
        print(f"🤖 [LLM PROMPT] Provider: {self.provider.upper()} | Model: {model_name}".center(80))
        print("-" * 80)
        for group in messages:
            for msg in group:
                role = msg.type.upper()
                print(f"[{role} MESSAGE]:\n{msg.content}\n")
        print("-" * 80)

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        print("📤 [AGENT RESPONSE]:")
        if hasattr(response, "generations"):
            for gen_list in response.generations:
                for gen in gen_list:
                    print(gen.text)
        elif hasattr(response, "text"):
            print(response.text)
        else:
            print(str(response))
        print("=" * 80 + "\n")

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        print(f"❌ [LLM ERROR]: {error}")
        print("=" * 80 + "\n")


class RestGeminiChatModel(BaseChatModel):
    """
    Direct REST-backed ChatModel for Google Gemini API.
    Zero external dependencies beyond requests and langchain_core.
    """
    model_name: str = "gemini-1.5-flash"
    api_key: str = ""
    temperature: float = 0.2
    max_output_tokens: int = 4096

    @property
    def _llm_type(self) -> str:
        return "rest_gemini_chat"

    def _convert_messages_to_gemini(self, messages: List[BaseMessage]) -> Dict[str, Any]:
        contents = []
        system_instruction = None

        for msg in messages:
            if isinstance(msg, SystemMessage):
                system_instruction = {"parts": [{"text": msg.content}]}
            elif isinstance(msg, HumanMessage):
                contents.append({
                    "role": "user",
                    "parts": [{"text": msg.content}]
                })
            elif isinstance(msg, AIMessage):
                contents.append({
                    "role": "model",
                    "parts": [{"text": msg.content}]
                })
            else:
                contents.append({
                    "role": "user",
                    "parts": [{"text": str(msg.content)}]
                })

        payload: Dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_output_tokens
            }
        }
        if system_instruction:
            payload["systemInstruction"] = system_instruction
        return payload

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> ChatResult:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent?key={self.api_key}"
        payload = self._convert_messages_to_gemini(messages)
        if stop:
            payload["generationConfig"]["stopSequences"] = stop

        resp = requests.post(url, json=payload, timeout=60)
        if resp.status_code != 200:
            raise RuntimeError(f"Gemini API error ({resp.status_code}): {resp.text}")

        data = resp.json()
        try:
            candidate = data["candidates"][0]
            text = candidate["content"]["parts"][0]["text"]
        except (KeyError, IndexError) as err:
            raise RuntimeError(f"Unexpected Gemini response structure: {data}") from err

        gen = ChatGeneration(message=AIMessage(content=text))
        return ChatResult(generations=[gen])


def get_available_ollama_llama_model(base_url: str = "http://localhost:11434") -> str:
    """Discovers available lightweight Llama models on local Ollama, prioritizing 1b / 14b / 8b over 70b."""
    if _config and _config.ollama_model:
        return _config.ollama_model
    if os.getenv("OLLAMA_MODEL"):
        return os.environ["OLLAMA_MODEL"]

    try:
        r = requests.get(f"{base_url}/api/tags", timeout=3).json()
        names = [m["name"] for m in r.get("models", [])]
        # Prioritize lightweight models for responsive execution
        for candidate in ["llama3.2:1b", "qwen2.5:14b", "llama3:8b", "llama3.2", "llama3:70b"]:
            for name in names:
                if candidate in name.lower():
                    return name
        for name in names:
            if "llama" in name.lower():
                return name
        if names:
            return names[0]
    except Exception as e:
        logger.warning(f"Could not reach Ollama at {base_url}: {e}")
    return "llama3.2:1b"


def get_llm(
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
    temperature: Optional[float] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    verbose: Optional[bool] = None
) -> BaseChatModel:
    """
    Factory function returning the configured LLM.
    Settings are resolved from config.yaml / .env if not explicitly passed as arguments.
    
    If verbose is True, prompt and agent responses are printed in the terminal on every LLM call.
    """
    # 1. Resolve parameters from arguments or config
    cfg_provider = _config.provider if _config else (os.getenv("LLM_PROVIDER") or "ollama")
    chosen_provider = (provider or cfg_provider).strip().lower()

    cfg_temp = _config.temperature if _config else 0.2
    chosen_temp = temperature if temperature is not None else cfg_temp

    cfg_verbose = _config.verbose if _config else False
    is_verbose = verbose if verbose is not None else cfg_verbose

    gemini_key = api_key or (_config.gemini_api_key if _config else (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")))
    ollama_base = base_url or (_config.ollama_base_url if _config else (os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434"))

    callbacks = []

    # 2. Gemini API Provider
    if (chosen_provider == "gemini") or (not chosen_provider and gemini_key):
        if not gemini_key:
            logger.warning("Gemini requested or defaulted, but GEMINI_API_KEY not found. Falling back to local Ollama.")
        else:
            model = model_name or (_config.gemini_model if _config else (os.getenv("GEMINI_MODEL") or "gemini-1.5-flash"))
            logger.info(f"Initializing Gemini LLM: model={model} (verbose={is_verbose})")
            if is_verbose:
                callbacks.append(VerboseTerminalCallback(provider="Gemini", model=model))

            return RestGeminiChatModel(
                model_name=model,
                api_key=gemini_key,
                temperature=chosen_temp,
                callbacks=callbacks
            )

    # 3. Local Ollama Provider (Default fallback)
    from langchain_ollama import ChatOllama
    default_ollama = _config.ollama_model if _config else (os.getenv("OLLAMA_MODEL") or "llama3.2:1b")
    resolved_llama = model_name or default_ollama or get_available_ollama_llama_model(ollama_base)
    logger.info(f"Initializing Local Ollama LLM: model={resolved_llama} at {ollama_base} (verbose={is_verbose})")

    if is_verbose:
        callbacks.append(VerboseTerminalCallback(provider="Ollama", model=resolved_llama))

    return ChatOllama(
        model=resolved_llama,
        base_url=ollama_base,
        temperature=chosen_temp,
        num_predict=1000,
        timeout=45,
        callbacks=callbacks
    )
