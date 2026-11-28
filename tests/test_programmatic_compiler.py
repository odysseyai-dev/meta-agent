import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from src.meta_agent_madcoderme import CompiledAgentGraph, compile_graph, load_agent_config
from src.meta_agent_madcoderme import compiler as compiler_mod
from src.meta_agent_madcoderme.nodes import NetworkAgent


class MockAnswerLLM:
    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return AIMessage(content="SPHEREx is a NASA space telescope.")


def fake_create_agents(agent_list, tools, harness_defaults=None):
    agent = NetworkAgent()
    agent.id = "answerer"
    agent.input = {"question": "state.question"}
    agent.output = "state.answer"
    agent.agent = MockAnswerLLM()
    return [agent]


DIRECT_SPEC = {
    "schema_version": "1.0",
    "name": "Direct QA Network",
    "entry_node": "respond",
    "state": {
        "question": {"type": "str"},
        "answer": {"type": "str"},
    },
    "agents": {
        "answerer": {
            "input": {"question": "state.question"},
            "output": "state.answer",
            "harness": {"system_instruction": "Answer concisely."},
        }
    },
    "nodes": [
        {
            "id": "respond",
            "agent": "answerer",
            "routing": [{"when": "true", "to": "end"}],
        }
    ],
}

INTERRUPT_YAML = """schema_version: "1.0"
name: Interrupt QA Network
entry_node: ask
state:
  question: { type: str }
  answer: { type: str }
agents:
  answerer:
    input: { question: state.question }
    output: state.answer
    harness:
      system_instruction: "Answer concisely."
nodes:
  - id: ask
    type: human_in_the_loop
    input_type: text
    input_state: question
    routing:
      - { when: "state.question != null", to: respond }
  - id: respond
    agent: answerer
    routing:
      - { when: "true", to: end }
"""


class ProgrammaticCompilerTests(unittest.TestCase):
    def test_compile_from_dict_and_run_with_dynamic_input_and_output_keys(self):
        with patch.object(compiler_mod, "create_agents", side_effect=fake_create_agents):
            compiled = compile_graph(DIRECT_SPEC)

        self.assertIsInstance(compiled, CompiledAgentGraph)
        self.assertIsInstance(compiled.checkpointer, InMemorySaver)
        self.assertIn("respond", compiled.get_graph().nodes)

        result = compiled.run({"question": "What is SPHEREx?"}, output_keys=["question", "answer"])
        self.assertEqual(
            result,
            {
                "question": "What is SPHEREx?",
                "answer": "SPHEREx is a NASA space telescope.",
            },
        )

    def test_compile_from_yaml_string_and_keyword_overrides(self):
        with patch.object(compiler_mod, "create_agents", side_effect=fake_create_agents):
            compiled = compile_graph(INTERRUPT_YAML)

        # Without on_interrupt, run() returns the interrupted state so callers can handle it manually.
        paused = compiled.run(thread_id="custom-thread")
        self.assertIn("__interrupt__", paused)

        resumed = compiled.resume("What is SPHEREx?", thread_id="custom-thread")
        self.assertEqual(resumed["question"], "What is SPHEREx?")
        self.assertEqual(resumed["answer"], "SPHEREx is a NASA space telescope.")

    def test_compile_from_file_with_on_interrupt_callback_and_stream(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            yaml_path = Path(tmpdir) / "qa.agent.yaml"
            yaml_path.write_text(INTERRUPT_YAML, encoding="utf-8")

            with patch.object(compiler_mod, "create_agents", side_effect=fake_create_agents):
                compiled = compile_graph(yaml_path)

            prompts = []

            def handle_interrupt(payload):
                prompts.append(payload.get("prompt"))
                return "What is SPHEREx?"

            result = compiled.run(on_interrupt=handle_interrupt, thread_id="cb-thread")
            self.assertEqual(prompts, ["Please provide input for question"])
            self.assertEqual(result["answer"], "SPHEREx is a NASA space telescope.")

            # Direct stream usage on a non-interrupt graph
            with patch.object(compiler_mod, "create_agents", side_effect=fake_create_agents):
                direct = compile_graph(DIRECT_SPEC)
            chunks = list(direct.stream(question="Stream test", thread_id="stream-thread"))
            self.assertTrue(len(chunks) >= 1)
            self.assertEqual(chunks[-1]["answer"], "SPHEREx is a NASA space telescope.")

    def test_async_arun_and_aresume(self):
        async def _exercise():
            with patch.object(compiler_mod, "create_agents", side_effect=fake_create_agents):
                compiled = compile_graph(INTERRUPT_YAML)

            async def async_handler(payload):
                return "Async SPHEREx question"

            result = await compiled.arun(on_interrupt=async_handler, thread_id="async-thread")
            self.assertEqual(result["question"], "Async SPHEREx question")
            self.assertEqual(result["answer"], "SPHEREx is a NASA space telescope.")

        asyncio.run(_exercise())

    def test_load_agent_config_errors(self):
        with self.assertRaises(FileNotFoundError):
            load_agent_config("/nonexistent/path/missing.agent.yaml")
        with self.assertRaises(TypeError):
            load_agent_config(123)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
