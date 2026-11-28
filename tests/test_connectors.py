import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.meta_agent_madcoderme import (
    AnthropicConnector,
    AzureOpenAIConnector,
    BaseConnector,
    BedrockConnector,
    ClaudeConnector,
    CohereConnector,
    DeepSeekConnector,
    FireworksConnector,
    GeminiConnector,
    GroqConnector,
    MistralConnector,
    NetworkAgent,
    OllamaConnector,
    OpenAIConnector,
    OpenRouterConnector,
    PerplexityConnector,
    TogetherConnector,
    XAIConnector,
    build_llm_from_config,
    get_connector,
    get_model_capabilities,
    get_provider_spec,
    list_models,
    list_supported_providers,
    normalize_provider,
    register_connector,
)


class ConnectorsTests(unittest.TestCase):
    def test_provider_normalization_and_inference(self):
        self.assertEqual(normalize_provider("gemini"), "google-genai")
        self.assertEqual(normalize_provider("google_genai"), "google-genai")
        self.assertEqual(normalize_provider("openai"), "openai")
        self.assertEqual(normalize_provider("gpt"), "openai")
        self.assertEqual(normalize_provider("claude"), "anthropic")
        self.assertEqual(normalize_provider("anthropic"), "anthropic")
        self.assertEqual(normalize_provider("mistral"), "mistralai")
        self.assertEqual(normalize_provider("grok"), "xai")
        self.assertEqual(normalize_provider("pplx"), "perplexity")
        self.assertEqual(normalize_provider("azure"), "azure_openai")

        self.assertEqual(normalize_provider(None, model="gpt-5.4"), "openai")
        self.assertEqual(normalize_provider(None, model="o3-mini"), "openai")
        self.assertEqual(normalize_provider(None, model="claude-sonnet-4-6"), "anthropic")
        self.assertEqual(normalize_provider(None, model="gemini-3.6-flash"), "google-genai")
        self.assertEqual(normalize_provider(None, model="deepseek-chat"), "deepseek")
        self.assertEqual(normalize_provider(None, model="grok-3"), "xai")
        self.assertEqual(normalize_provider(None, model="mistral-large-latest"), "mistralai")
        self.assertEqual(normalize_provider(None, model="command-r-plus"), "cohere")
        self.assertEqual(normalize_provider(None, model="sonar-pro"), "perplexity")

    def test_specs_and_capabilities_without_hardcoded_model_lists(self):
        providers = list_supported_providers()
        for expected in (
            "google-genai",
            "openai",
            "anthropic",
            "groq",
            "deepseek",
            "xai",
            "mistralai",
            "cohere",
            "ollama",
            "openrouter",
            "together",
            "fireworks",
            "perplexity",
            "bedrock",
            "azure_openai",
        ):
            self.assertIn(expected, providers)

        self.assertEqual(get_provider_spec("claude").package, "langchain-anthropic")
        self.assertEqual(get_provider_spec("groq").package, "langchain-groq")
        self.assertEqual(get_provider_spec("ollama").package, "langchain-ollama")
        self.assertFalse(hasattr(get_provider_spec("openai"), "models"))

        self.assertFalse(get_model_capabilities("o3-mini", "openai")["temperature"])
        self.assertFalse(get_model_capabilities("deepseek-reasoner", "deepseek")["temperature"])
        self.assertTrue(get_model_capabilities("gpt-5.4", "openai")["temperature"])
        self.assertTrue(get_model_capabilities("claude-sonnet-4-6", "claude")["temperature"])

    def test_remote_model_discovery_across_providers(self):
        fake_gemini_client = MagicMock()
        fake_gemini_client.models.list.return_value = [
            SimpleNamespace(name="models/gemini-3.6-flash"),
            SimpleNamespace(name="models/gemini-3.6-pro"),
        ]
        with patch("google.genai.Client", return_value=fake_gemini_client):
            self.assertEqual(
                list_models("gemini", api_key="gem-key"),
                {"google-genai": ["gemini-3.6-flash", "gemini-3.6-pro"]},
            )

        openai_compat_cases = [
            ("openai", "sk-openai", "https://api.openai.com/v1/models", {"data": [{"id": "gpt-5.4"}]}),
            ("groq", "sk-groq", "https://api.groq.com/openai/v1/models", {"data": [{"id": "llama-3.3-70b-versatile"}]}),
            ("deepseek", "sk-ds", "https://api.deepseek.com/models", {"data": [{"id": "deepseek-chat"}]}),
            ("xai", "sk-xai", "https://api.x.ai/v1/models", {"data": [{"id": "grok-3"}]}),
            ("mistral", "sk-mis", "https://api.mistral.ai/v1/models", {"data": [{"id": "mistral-large-latest"}]}),
            ("openrouter", "sk-or", "https://openrouter.ai/api/v1/models", {"data": [{"id": "openai/gpt-5.4"}]}),
            ("together", "sk-tog", "https://api.together.xyz/v1/models", [{"id": "meta-llama/Llama-3.3-70B"}]),
            ("fireworks", "sk-fw", "https://api.fireworks.ai/inference/v1/models", {"data": [{"id": "accounts/fireworks/models/llama-v3p3-70b-instruct"}]}),
        ]
        for prov, key, expected_url, payload in openai_compat_cases:
            with patch("src.meta_agent_madcoderme.connectors._http_get_json", return_value=payload) as mock_get:
                res = list_models(prov, api_key=key)
                canonical = normalize_provider(prov)
                self.assertEqual(len(res[canonical]), 1)
                mock_get.assert_called_once_with(
                    expected_url,
                    headers={"Authorization": f"Bearer {key}"},
                    timeout=15.0,
                )

        with patch(
            "src.meta_agent_madcoderme.connectors._http_get_json",
            return_value={"data": [{"id": "claude-sonnet-4-6"}]},
        ) as mock_get:
            self.assertEqual(list_models("claude", api_key="sk-ant"), {"anthropic": ["claude-sonnet-4-6"]})
            mock_get.assert_called_once_with(
                "https://api.anthropic.com/v1/models",
                headers={"x-api-key": "sk-ant", "anthropic-version": "2023-06-01"},
                timeout=15.0,
            )

        with patch(
            "src.meta_agent_madcoderme.connectors._http_get_json",
            return_value={"models": [{"name": "command-r-plus"}]},
        ) as mock_get:
            self.assertEqual(list_models("cohere", api_key="sk-coh"), {"cohere": ["command-r-plus"]})
            mock_get.assert_called_once_with(
                "https://api.cohere.com/v1/models",
                headers={"Authorization": "Bearer sk-coh"},
                timeout=15.0,
            )

        with patch(
            "src.meta_agent_madcoderme.connectors._http_get_json",
            return_value={"models": [{"name": "llama3.3:latest"}]},
        ) as mock_get:
            self.assertEqual(list_models("ollama"), {"ollama": ["llama3.3:latest"]})
            mock_get.assert_called_once_with("http://localhost:11434/api/tags", headers={}, timeout=15.0)

    def test_connector_lookup_and_api_key_resolution(self):
        self.assertIsInstance(get_connector("gemini"), GeminiConnector)
        self.assertIsInstance(get_connector("openai"), OpenAIConnector)
        self.assertIsInstance(get_connector("claude"), ClaudeConnector)
        self.assertIs(AnthropicConnector, ClaudeConnector)
        self.assertIsInstance(get_connector("groq"), GroqConnector)
        self.assertIsInstance(get_connector("deepseek"), DeepSeekConnector)
        self.assertIsInstance(get_connector("xai"), XAIConnector)
        self.assertIsInstance(get_connector("mistral"), MistralConnector)
        self.assertIsInstance(get_connector("cohere"), CohereConnector)
        self.assertIsInstance(get_connector("ollama"), OllamaConnector)
        self.assertIsInstance(get_connector("openrouter"), OpenRouterConnector)
        self.assertIsInstance(get_connector("together"), TogetherConnector)
        self.assertIsInstance(get_connector("fireworks"), FireworksConnector)
        self.assertIsInstance(get_connector("perplexity"), PerplexityConnector)
        self.assertIsInstance(get_connector("bedrock"), BedrockConnector)
        self.assertIsInstance(get_connector("azure"), AzureOpenAIConnector)

        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-openai", "ANTHROPIC_API_KEY": "sk-ant-test"}, clear=False):
            self.assertEqual(get_connector("openai").resolve_api_key(), "sk-test-openai")
            self.assertEqual(get_connector("claude").resolve_api_key(), "sk-ant-test")

    def test_build_chat_model_for_popular_providers(self):
        fake_llm = MagicMock()
        with patch("langchain.chat_models.init_chat_model", return_value=fake_llm) as mock_init:
            with patch.dict(os.environ, {"GROQ_API_KEY": "sk-groq"}, clear=False):
                res = build_llm_from_config(
                    {"provider": "groq", "model": "llama-3.3-70b-versatile", "temperature": 0.2}
                )
            self.assertIs(res, fake_llm)
            mock_init.assert_called_once_with(
                model="llama-3.3-70b-versatile",
                model_provider="groq",
                temperature=0.2,
                api_key="sk-groq",
            )

        with patch("langchain.chat_models.init_chat_model", return_value=fake_llm) as mock_init:
            build_llm_from_config({"provider": "ollama", "model": "llama3.3", "base_url": "http://localhost:11434"})
            mock_init.assert_called_once_with(
                model="llama3.3",
                model_provider="ollama",
                temperature=0.2,
                base_url="http://localhost:11434",
            )

    def test_missing_provider_package_raises_actionable_error(self):
        with patch("langchain.chat_models.init_chat_model", side_effect=ImportError("No module named 'langchain_groq'")):
            with self.assertRaises(ImportError) as ctx:
                get_connector("groq").build_chat_model("llama-3.3-70b-versatile")
            self.assertIn("langchain-groq", str(ctx.exception))

    def test_network_agent_uses_connector_for_react(self):
        fake_chat = MagicMock()
        fake_react = MagicMock()
        agent = NetworkAgent()
        agent.type = "react"
        agent.harness["llm_config"] = {"provider": "claude", "model": "claude-sonnet-4-6", "temperature": 0.2}
        agent.harness["system_instruction"] = "Be concise."

        with (
            patch("langchain.chat_models.init_chat_model", return_value=fake_chat),
            patch("langchain.agents.create_agent", return_value=fake_react) as mock_create,
        ):
            agent.create()
            self.assertIs(agent.get_agent(), fake_react)
            mock_create.assert_called_once_with(
                model=fake_chat,
                tools=None,
                system_prompt="Be concise.",
            )

    def test_register_custom_connector(self):
        class CustomConnector(BaseConnector):
            provider = "my-custom"
            default_model = "custom-1"

        custom = CustomConnector()
        register_connector("my-custom", custom)
        self.assertIs(get_connector("my-custom"), custom)


if __name__ == "__main__":
    unittest.main()
