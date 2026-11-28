"""Unified provider connectors and remote model discovery for popular LLM providers."""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class ProviderSpec:
    """Metadata for an LLM provider (without a hardcoded model list)."""

    provider: str
    display_name: str
    aliases: Tuple[str, ...]
    env_vars: Tuple[str, ...]
    package: str
    default_model: Optional[str] = None
    reasoning_prefixes: Tuple[str, ...] = ()


PROVIDER_SPECS: Dict[str, ProviderSpec] = {
    "google-genai": ProviderSpec(
        provider="google-genai",
        display_name="Google Gemini",
        aliases=("google-genai", "google_genai", "gemini", "google"),
        env_vars=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        package="langchain-google-genai",
        default_model="gemini-3.6-flash",
    ),
    "openai": ProviderSpec(
        provider="openai",
        display_name="OpenAI",
        aliases=("openai", "gpt"),
        env_vars=("OPENAI_API_KEY",),
        package="langchain-openai",
        reasoning_prefixes=("o1", "o3", "o4"),
    ),
    "anthropic": ProviderSpec(
        provider="anthropic",
        display_name="Anthropic Claude",
        aliases=("anthropic", "claude"),
        env_vars=("ANTHROPIC_API_KEY",),
        package="langchain-anthropic",
    ),
    "groq": ProviderSpec(
        provider="groq",
        display_name="Groq",
        aliases=("groq",),
        env_vars=("GROQ_API_KEY",),
        package="langchain-groq",
    ),
    "deepseek": ProviderSpec(
        provider="deepseek",
        display_name="DeepSeek",
        aliases=("deepseek",),
        env_vars=("DEEPSEEK_API_KEY",),
        package="langchain-deepseek",
        reasoning_prefixes=("deepseek-reasoner",),
    ),
    "xai": ProviderSpec(
        provider="xai",
        display_name="xAI Grok",
        aliases=("xai", "grok"),
        env_vars=("XAI_API_KEY",),
        package="langchain-xai",
    ),
    "mistralai": ProviderSpec(
        provider="mistralai",
        display_name="Mistral AI",
        aliases=("mistralai", "mistral"),
        env_vars=("MISTRAL_API_KEY",),
        package="langchain-mistralai",
    ),
    "cohere": ProviderSpec(
        provider="cohere",
        display_name="Cohere",
        aliases=("cohere",),
        env_vars=("COHERE_API_KEY", "CO_API_KEY"),
        package="langchain-cohere",
    ),
    "ollama": ProviderSpec(
        provider="ollama",
        display_name="Ollama",
        aliases=("ollama",),
        env_vars=(),
        package="langchain-ollama",
    ),
    "openrouter": ProviderSpec(
        provider="openrouter",
        display_name="OpenRouter",
        aliases=("openrouter",),
        env_vars=("OPENROUTER_API_KEY",),
        package="langchain-openrouter",
    ),
    "together": ProviderSpec(
        provider="together",
        display_name="Together AI",
        aliases=("together", "togetherai"),
        env_vars=("TOGETHER_API_KEY",),
        package="langchain-together",
    ),
    "fireworks": ProviderSpec(
        provider="fireworks",
        display_name="Fireworks AI",
        aliases=("fireworks", "fireworks-ai"),
        env_vars=("FIREWORKS_API_KEY",),
        package="langchain-fireworks",
    ),
    "perplexity": ProviderSpec(
        provider="perplexity",
        display_name="Perplexity",
        aliases=("perplexity", "pplx"),
        env_vars=("PPLX_API_KEY", "PERPLEXITY_API_KEY"),
        package="langchain-perplexity",
    ),
    "bedrock": ProviderSpec(
        provider="bedrock",
        display_name="AWS Bedrock",
        aliases=("bedrock", "aws-bedrock"),
        env_vars=("AWS_ACCESS_KEY_ID",),
        package="langchain-aws",
    ),
    "azure_openai": ProviderSpec(
        provider="azure_openai",
        display_name="Azure OpenAI",
        aliases=("azure_openai", "azure-openai", "azure"),
        env_vars=("AZURE_OPENAI_API_KEY",),
        package="langchain-openai",
        reasoning_prefixes=("o1", "o3", "o4"),
    ),
}

_PROVIDER_ALIASES: Dict[str, str] = {
    alias.lower(): spec.provider
    for spec in PROVIDER_SPECS.values()
    for alias in spec.aliases
}


def normalize_provider(provider: Optional[str] = None, model: Optional[str] = None) -> str:
    """Normalize provider aliases (e.g. ``claude`` -> ``anthropic``, ``mistral`` -> ``mistralai``).

    When ``provider`` is omitted, infers it from the ``model`` name prefix and
    falls back to ``google-genai``.
    """
    if provider:
        cleaned = str(provider).strip().lower()
        if cleaned in _PROVIDER_ALIASES:
            return _PROVIDER_ALIASES[cleaned]
        return str(provider).strip()

    if model:
        lowered = str(model).strip().lower()
        if ":" in lowered:
            prefix = lowered.split(":", 1)[0]
            return _PROVIDER_ALIASES.get(prefix, prefix)
        if lowered.startswith(("gpt-", "chatgpt-", "o1", "o3", "o4")):
            return "openai"
        if lowered.startswith("claude"):
            return "anthropic"
        if lowered.startswith("gemini"):
            return "google-genai"
        if lowered.startswith("deepseek"):
            return "deepseek"
        if lowered.startswith("grok"):
            return "xai"
        if lowered.startswith(("mistral", "mixtral", "codestral", "pixtral")):
            return "mistralai"
        if lowered.startswith("command"):
            return "cohere"
        if lowered.startswith("sonar"):
            return "perplexity"
        if lowered.startswith("accounts/fireworks"):
            return "fireworks"
        if lowered.startswith(("amazon.", "anthropic.", "meta.")):
            return "bedrock"

    return "google-genai"


def get_provider_spec(provider: str) -> Optional[ProviderSpec]:
    """Return the ``ProviderSpec`` for a provider name or alias, if known."""
    return PROVIDER_SPECS.get(normalize_provider(provider))


def list_supported_providers() -> List[str]:
    """Return canonical names of all built-in model providers."""
    return list(PROVIDER_SPECS.keys())


def get_model_capabilities(model: str, provider: Optional[str] = None) -> Dict[str, Any]:
    """Return capability flags for a model (e.g. whether ``temperature`` is supported)."""
    canonical = normalize_provider(provider, model=model)
    spec = PROVIDER_SPECS.get(canonical)
    lowered = str(model or "").strip().lower()
    supports_temp = True
    if spec and spec.reasoning_prefixes and lowered.startswith(spec.reasoning_prefixes):
        supports_temp = False
    return {
        "provider": canonical,
        "model": model,
        "temperature": supports_temp,
        "tools": True,
        "streaming": True,
    }


def _http_get_json(url: str, headers: Mapping[str, str], timeout: float = 15.0) -> Any:
    req = urllib.request.Request(url, headers=dict(headers), method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class BaseConnector:
    """Base connector wrapping LangChain chat model construction and remote model discovery."""

    provider: str = "google-genai"
    env_vars: Tuple[str, ...] = ()
    package: str = ""
    default_model: Optional[str] = None

    def __init__(self, provider: Optional[str] = None):
        if provider is not None:
            self.provider = normalize_provider(provider)
            spec = PROVIDER_SPECS.get(self.provider)
            if spec:
                self.env_vars = spec.env_vars
                self.package = spec.package
                self.default_model = spec.default_model

    def resolve_api_key(
        self,
        llm_cfg: Optional[Mapping[str, Any]] = None,
        api_key: Optional[str] = None,
    ) -> Optional[str]:
        """Resolve an API key from explicit value, config ``api_key_env``, or provider env vars."""
        if api_key:
            return api_key
        if llm_cfg:
            if llm_cfg.get("api_key"):
                return str(llm_cfg["api_key"])
            env_name = llm_cfg.get("api_key_env")
            if env_name and os.environ.get(str(env_name)):
                return os.environ[str(env_name)]
        for env_name in self.env_vars:
            val = os.environ.get(env_name)
            if val:
                return val
        return None

    def list_models(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 15.0,
    ) -> List[str]:
        """Fetch available model IDs from the provider's remote API."""
        raise NotImplementedError(
            f"Remote model listing is not implemented for provider '{self.provider}'."
        )

    def _prepare_init_kwargs(
        self,
        model_name: str,
        *,
        temperature: Optional[float] = 0.2,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        init_kwargs: Dict[str, Any] = dict(kwargs)
        caps = get_model_capabilities(model_name, provider=self.provider)
        if temperature is not None and caps.get("temperature", True):
            init_kwargs["temperature"] = temperature
        if api_key is not None:
            init_kwargs["api_key"] = api_key
        if base_url is not None:
            init_kwargs["base_url"] = base_url
        if max_tokens is not None:
            init_kwargs["max_tokens"] = max_tokens
        if timeout is not None:
            init_kwargs["timeout"] = timeout
        if max_retries is not None:
            init_kwargs["max_retries"] = max_retries
        return init_kwargs

    def build_chat_model(
        self,
        model: Optional[str] = None,
        *,
        temperature: Optional[float] = 0.2,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
        **kwargs: Any,
    ) -> Any:
        """Instantiate a LangChain chat model for this provider."""
        from langchain.chat_models import init_chat_model

        model_name = model or self.default_model
        if not model_name:
            raise ValueError(
                f"A model name is required for provider '{self.provider}'. "
                "Query connector.list_models() to discover available models from the remote API."
            )
        if isinstance(model_name, str) and ":" in model_name:
            _, model_name = model_name.split(":", 1)

        resolved_key = self.resolve_api_key(api_key=api_key)
        init_kwargs = self._prepare_init_kwargs(
            model_name,
            temperature=temperature,
            api_key=resolved_key,
            base_url=base_url,
            max_tokens=max_tokens,
            timeout=timeout,
            max_retries=max_retries,
            **kwargs,
        )

        try:
            return init_chat_model(
                model=model_name,
                model_provider=self.provider,
                **init_kwargs,
            )
        except (ImportError, ModuleNotFoundError) as exc:
            pkg_hint = f" Install `{self.package}`." if self.package else ""
            raise ImportError(
                f"Unable to initialize provider '{self.provider}' for model '{model_name}'.{pkg_hint}"
            ) from exc

    def build_react_agent(
        self,
        model: Optional[str] = None,
        *,
        system_prompt: str = "",
        tools: Optional[Sequence[Any]] = None,
        temperature: Optional[float] = 0.2,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
        **kwargs: Any,
    ) -> Any:
        """Instantiate a LangChain ReAct agent backed by this connector's chat model."""
        from langchain.agents import create_agent

        chat_model = self.build_chat_model(
            model=model,
            temperature=temperature,
            api_key=api_key,
            base_url=base_url,
            max_tokens=max_tokens,
            timeout=timeout,
            max_retries=max_retries,
            **kwargs,
        )
        return create_agent(
            model=chat_model,
            tools=list(tools) if tools else None,
            system_prompt=system_prompt,
        )


class OpenAICompatibleConnector(BaseConnector):
    """Shared connector for providers exposing an OpenAI-compatible ``/models`` REST API."""

    default_base_url: str = ""
    base_url_env: Optional[str] = None

    def _resolve_base_url(self, base_url: Optional[str] = None) -> str:
        env_val = os.environ.get(self.base_url_env) if self.base_url_env else None
        return (base_url or env_val or self.default_base_url).rstrip("/")

    def list_models(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 15.0,
    ) -> List[str]:
        resolved_key = self.resolve_api_key(api_key=api_key)
        if not resolved_key:
            env_hint = self.env_vars[0] if self.env_vars else "API key"
            raise ValueError(f"{env_hint} (or explicit api_key) is required to list {self.provider} models.")
        root = self._resolve_base_url(base_url)
        payload = _http_get_json(
            f"{root}/models",
            headers={"Authorization": f"Bearer {resolved_key}"},
            timeout=timeout,
        )
        items = payload if isinstance(payload, list) else payload.get("data", [])
        return [item["id"] for item in items if isinstance(item, Mapping) and "id" in item]


class GeminiConnector(BaseConnector):
    """Connector for Google Gemini models via ``langchain-google-genai`` and ``google-genai``."""

    provider = "google-genai"
    env_vars = PROVIDER_SPECS["google-genai"].env_vars
    package = PROVIDER_SPECS["google-genai"].package
    default_model = PROVIDER_SPECS["google-genai"].default_model

    def list_models(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 15.0,
    ) -> List[str]:
        from google import genai

        resolved_key = self.resolve_api_key(api_key=api_key)
        client = genai.Client(api_key=resolved_key)
        models: List[str] = []
        for entry in client.models.list():
            name = getattr(entry, "name", None) or str(entry)
            if name.startswith("models/"):
                name = name[len("models/"):]
            models.append(name)
        return models


class OpenAIConnector(OpenAICompatibleConnector):
    """Connector for OpenAI models via ``langchain-openai`` and the OpenAI Models API."""

    provider = "openai"
    env_vars = PROVIDER_SPECS["openai"].env_vars
    package = PROVIDER_SPECS["openai"].package
    default_base_url = "https://api.openai.com/v1"
    base_url_env = "OPENAI_BASE_URL"

    def _prepare_init_kwargs(
        self,
        model_name: str,
        *,
        base_url: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        resolved_base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        return super()._prepare_init_kwargs(
            model_name,
            base_url=resolved_base_url,
            **kwargs,
        )


class ClaudeConnector(BaseConnector):
    """Connector for Anthropic Claude models via ``langchain-anthropic`` and the Anthropic Models API."""

    provider = "anthropic"
    env_vars = PROVIDER_SPECS["anthropic"].env_vars
    package = PROVIDER_SPECS["anthropic"].package

    def list_models(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 15.0,
    ) -> List[str]:
        resolved_key = self.resolve_api_key(api_key=api_key)
        if not resolved_key:
            raise ValueError("ANTHROPIC_API_KEY (or explicit api_key) is required to list Claude models.")
        root = (base_url or os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com/v1").rstrip("/")
        payload = _http_get_json(
            f"{root}/models",
            headers={
                "x-api-key": resolved_key,
                "anthropic-version": "2023-06-01",
            },
            timeout=timeout,
        )
        return [item["id"] for item in payload.get("data", []) if "id" in item]


AnthropicConnector = ClaudeConnector


class GroqConnector(OpenAICompatibleConnector):
    """Connector for Groq models via ``langchain-groq`` and Groq's Models API."""

    provider = "groq"
    env_vars = PROVIDER_SPECS["groq"].env_vars
    package = PROVIDER_SPECS["groq"].package
    default_base_url = "https://api.groq.com/openai/v1"
    base_url_env = "GROQ_BASE_URL"


class DeepSeekConnector(OpenAICompatibleConnector):
    """Connector for DeepSeek models via ``langchain-deepseek`` and DeepSeek's Models API."""

    provider = "deepseek"
    env_vars = PROVIDER_SPECS["deepseek"].env_vars
    package = PROVIDER_SPECS["deepseek"].package
    default_base_url = "https://api.deepseek.com"
    base_url_env = "DEEPSEEK_BASE_URL"


class XAIConnector(OpenAICompatibleConnector):
    """Connector for xAI Grok models via ``langchain-xai`` and xAI's Models API."""

    provider = "xai"
    env_vars = PROVIDER_SPECS["xai"].env_vars
    package = PROVIDER_SPECS["xai"].package
    default_base_url = "https://api.x.ai/v1"
    base_url_env = "XAI_BASE_URL"


class MistralConnector(OpenAICompatibleConnector):
    """Connector for Mistral AI models via ``langchain-mistralai`` and Mistral's Models API."""

    provider = "mistralai"
    env_vars = PROVIDER_SPECS["mistralai"].env_vars
    package = PROVIDER_SPECS["mistralai"].package
    default_base_url = "https://api.mistral.ai/v1"
    base_url_env = "MISTRAL_BASE_URL"


class OpenRouterConnector(OpenAICompatibleConnector):
    """Connector for OpenRouter models via ``langchain-openrouter`` and OpenRouter's Models API."""

    provider = "openrouter"
    env_vars = PROVIDER_SPECS["openrouter"].env_vars
    package = PROVIDER_SPECS["openrouter"].package
    default_base_url = "https://openrouter.ai/api/v1"
    base_url_env = "OPENROUTER_BASE_URL"


class TogetherConnector(OpenAICompatibleConnector):
    """Connector for Together AI models via ``langchain-together`` and Together's Models API."""

    provider = "together"
    env_vars = PROVIDER_SPECS["together"].env_vars
    package = PROVIDER_SPECS["together"].package
    default_base_url = "https://api.together.xyz/v1"
    base_url_env = "TOGETHER_BASE_URL"


class FireworksConnector(OpenAICompatibleConnector):
    """Connector for Fireworks AI models via ``langchain-fireworks`` and Fireworks' Models API."""

    provider = "fireworks"
    env_vars = PROVIDER_SPECS["fireworks"].env_vars
    package = PROVIDER_SPECS["fireworks"].package
    default_base_url = "https://api.fireworks.ai/inference/v1"
    base_url_env = "FIREWORKS_BASE_URL"


class CohereConnector(BaseConnector):
    """Connector for Cohere models via ``langchain-cohere`` and Cohere's Models API."""

    provider = "cohere"
    env_vars = PROVIDER_SPECS["cohere"].env_vars
    package = PROVIDER_SPECS["cohere"].package

    def list_models(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 15.0,
    ) -> List[str]:
        resolved_key = self.resolve_api_key(api_key=api_key)
        if not resolved_key:
            raise ValueError("COHERE_API_KEY (or explicit api_key) is required to list Cohere models.")
        root = (base_url or os.environ.get("COHERE_BASE_URL") or "https://api.cohere.com/v1").rstrip("/")
        payload = _http_get_json(
            f"{root}/models",
            headers={"Authorization": f"Bearer {resolved_key}"},
            timeout=timeout,
        )
        return [item["name"] for item in payload.get("models", []) if "name" in item]


class OllamaConnector(BaseConnector):
    """Connector for local/remote Ollama models via ``langchain-ollama`` and ``/api/tags``."""

    provider = "ollama"
    env_vars = PROVIDER_SPECS["ollama"].env_vars
    package = PROVIDER_SPECS["ollama"].package

    def list_models(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 15.0,
    ) -> List[str]:
        root = (base_url or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        payload = _http_get_json(f"{root}/api/tags", headers={}, timeout=timeout)
        return [item["name"] for item in payload.get("models", []) if "name" in item]


class PerplexityConnector(BaseConnector):
    """Connector for Perplexity Sonar models via ``langchain-perplexity``."""

    provider = "perplexity"
    env_vars = PROVIDER_SPECS["perplexity"].env_vars
    package = PROVIDER_SPECS["perplexity"].package


class BedrockConnector(BaseConnector):
    """Connector for AWS Bedrock models via ``langchain-aws``."""

    provider = "bedrock"
    env_vars = PROVIDER_SPECS["bedrock"].env_vars
    package = PROVIDER_SPECS["bedrock"].package


class AzureOpenAIConnector(BaseConnector):
    """Connector for Azure OpenAI deployments via ``langchain-openai``."""

    provider = "azure_openai"
    env_vars = PROVIDER_SPECS["azure_openai"].env_vars
    package = PROVIDER_SPECS["azure_openai"].package


CONNECTOR_REGISTRY: Dict[str, BaseConnector] = {
    "google-genai": GeminiConnector(),
    "openai": OpenAIConnector(),
    "anthropic": ClaudeConnector(),
    "groq": GroqConnector(),
    "deepseek": DeepSeekConnector(),
    "xai": XAIConnector(),
    "mistralai": MistralConnector(),
    "cohere": CohereConnector(),
    "ollama": OllamaConnector(),
    "openrouter": OpenRouterConnector(),
    "together": TogetherConnector(),
    "fireworks": FireworksConnector(),
    "perplexity": PerplexityConnector(),
    "bedrock": BedrockConnector(),
    "azure_openai": AzureOpenAIConnector(),
}


def register_connector(provider: str, connector: BaseConnector) -> None:
    """Register or override a connector instance for a provider name or alias."""
    CONNECTOR_REGISTRY[normalize_provider(provider)] = connector


def get_connector(provider: Optional[str] = None, model: Optional[str] = None) -> BaseConnector:
    """Look up the connector for a provider (or infer it from the model name)."""
    canonical = normalize_provider(provider, model=model)
    if canonical in CONNECTOR_REGISTRY:
        return CONNECTOR_REGISTRY[canonical]
    return BaseConnector(provider=canonical)


def list_models(
    provider: Optional[str] = None,
    *,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: float = 15.0,
) -> Dict[str, List[str]]:
    """Fetch available models from remote provider API(s) keyed by canonical provider name."""
    if provider is not None:
        connector = get_connector(provider)
        return {
            connector.provider: connector.list_models(
                api_key=api_key,
                base_url=base_url,
                timeout=timeout,
            )
        }

    return {
        name: CONNECTOR_REGISTRY[name].list_models(timeout=timeout)
        for name in PROVIDER_SPECS
    }


def build_llm_from_config(
    llm_cfg: Optional[Mapping[str, Any]],
    *,
    system_instruction: str = "",
    agent_type: str = "chat",
    tools: Optional[Sequence[Any]] = None,
) -> Any:
    """Build a chat model or ReAct agent from a YAML ``llm_config`` mapping."""
    cfg = dict(llm_cfg or {})
    raw_provider = cfg.get("provider") or cfg.get("model_provider")
    model = cfg.get("model")
    connector = get_connector(raw_provider, model=model)

    api_key = connector.resolve_api_key(llm_cfg=cfg)
    temperature = cfg.get("temperature", 0.2)
    base_url = cfg.get("base_url")
    max_tokens = cfg.get("max_tokens")
    timeout = cfg.get("timeout")
    max_retries = cfg.get("max_retries")
    extra_kwargs = dict(cfg.get("model_kwargs") or {})

    if agent_type == "react":
        return connector.build_react_agent(
            model=model,
            system_prompt=system_instruction,
            tools=tools,
            temperature=temperature,
            api_key=api_key,
            base_url=base_url,
            max_tokens=max_tokens,
            timeout=timeout,
            max_retries=max_retries,
            **extra_kwargs,
        )

    return connector.build_chat_model(
        model=model,
        temperature=temperature,
        api_key=api_key,
        base_url=base_url,
        max_tokens=max_tokens,
        timeout=timeout,
        max_retries=max_retries,
        **extra_kwargs,
    )
