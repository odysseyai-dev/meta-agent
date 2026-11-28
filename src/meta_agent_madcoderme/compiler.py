# compiler.py

import argparse
import inspect
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import yaml

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Send, interrupt, Command
from langgraph.graph.message import add_messages

from .graph import create_graph
from .memory import create_memory, apply_context_policy
from .nodes import create_agents
from .state import create_states
from .tools import create_tools


@dataclass
class CompiledAgentGraph:
    """Wrapper around a compiled LangGraph StateGraph with dynamic I/O helpers.

    Exposes the underlying LangGraph ``CompiledStateGraph`` via ``.graph`` (and
    forwards unknown attribute lookups directly to it) while providing ergonomic
    helpers for building dynamic initial state, running with custom interrupt
    handlers, streaming, and resuming execution programmatically.
    """

    graph: Any
    workflow: Any
    state_schema: Any
    config: Dict[str, Any]
    checkpointer: Optional[Any] = None
    store: Optional[Any] = None
    tools: Any = None
    agents: Any = None
    yaml_path: Optional[Path] = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.graph, name)

    def build_input(
        self,
        inputs: Optional[Union[Mapping[str, Any], Command]] = None,
        **overrides: Any,
    ) -> Union[Dict[str, Any], Command]:
        """Build a valid graph input payload from defaults, a mapping, and keyword overrides."""
        if isinstance(inputs, Command):
            return inputs

        annotations = getattr(self.state_schema, "__annotations__", {}) or {}
        state: Dict[str, Any] = {
            key: [] if key == "messages" else None
            for key in annotations.keys()
        }
        if inputs is not None:
            if not isinstance(inputs, Mapping):
                raise TypeError("inputs must be a mapping, Command, or None.")
            state.update(inputs)
        if overrides:
            state.update(overrides)
        return state

    def build_config(
        self,
        config: Optional[Dict[str, Any]] = None,
        *,
        thread_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build a LangGraph runnable config dict, ensuring a configurable thread_id."""
        resolved: Dict[str, Any] = dict(config) if config is not None else {}
        configurable = dict(resolved.get("configurable") or {})
        if thread_id is not None:
            configurable["thread_id"] = thread_id
        elif "thread_id" not in configurable:
            configurable["thread_id"] = "session-1"
        resolved["configurable"] = configurable
        return resolved

    @staticmethod
    def _extract_output(
        result: Any,
        output_keys: Optional[Sequence[str]] = None,
    ) -> Any:
        if output_keys is not None and isinstance(result, Mapping):
            return {key: result.get(key) for key in output_keys}
        return result

    def run(
        self,
        inputs: Optional[Union[Mapping[str, Any], Command]] = None,
        *,
        config: Optional[Dict[str, Any]] = None,
        thread_id: Optional[str] = None,
        on_interrupt: Optional[Callable[[Any], Any]] = None,
        output_keys: Optional[Sequence[str]] = None,
        **overrides: Any,
    ) -> Any:
        """Execute the compiled graph synchronously with dynamic input and optional interrupt handling."""
        graph_input = self.build_input(inputs, **overrides)
        run_config = self.build_config(config, thread_id=thread_id)
        result = self.graph.invoke(graph_input, run_config)

        if on_interrupt is not None:
            while isinstance(result, Mapping) and "__interrupt__" in result:
                interrupts = result["__interrupt__"]
                payload = interrupts[0].value if interrupts else None
                resume_value = on_interrupt(payload)
                result = self.graph.invoke(Command(resume=resume_value), config=run_config)

        return self._extract_output(result, output_keys)

    async def arun(
        self,
        inputs: Optional[Union[Mapping[str, Any], Command]] = None,
        *,
        config: Optional[Dict[str, Any]] = None,
        thread_id: Optional[str] = None,
        on_interrupt: Optional[Callable[[Any], Any]] = None,
        output_keys: Optional[Sequence[str]] = None,
        **overrides: Any,
    ) -> Any:
        """Execute the compiled graph asynchronously with dynamic input and optional interrupt handling."""
        graph_input = self.build_input(inputs, **overrides)
        run_config = self.build_config(config, thread_id=thread_id)
        result = await self.graph.ainvoke(graph_input, run_config)

        if on_interrupt is not None:
            while isinstance(result, Mapping) and "__interrupt__" in result:
                interrupts = result["__interrupt__"]
                payload = interrupts[0].value if interrupts else None
                resume_value = on_interrupt(payload)
                if inspect.isawaitable(resume_value):
                    resume_value = await resume_value
                result = await self.graph.ainvoke(Command(resume=resume_value), config=run_config)

        return self._extract_output(result, output_keys)

    def resume(
        self,
        value: Any,
        *,
        config: Optional[Dict[str, Any]] = None,
        thread_id: Optional[str] = None,
        on_interrupt: Optional[Callable[[Any], Any]] = None,
        output_keys: Optional[Sequence[str]] = None,
    ) -> Any:
        """Resume an interrupted graph execution with the provided value."""
        return self.run(
            Command(resume=value),
            config=config,
            thread_id=thread_id,
            on_interrupt=on_interrupt,
            output_keys=output_keys,
        )

    async def aresume(
        self,
        value: Any,
        *,
        config: Optional[Dict[str, Any]] = None,
        thread_id: Optional[str] = None,
        on_interrupt: Optional[Callable[[Any], Any]] = None,
        output_keys: Optional[Sequence[str]] = None,
    ) -> Any:
        """Asynchronously resume an interrupted graph execution with the provided value."""
        return await self.arun(
            Command(resume=value),
            config=config,
            thread_id=thread_id,
            on_interrupt=on_interrupt,
            output_keys=output_keys,
        )

    def stream(
        self,
        inputs: Optional[Union[Mapping[str, Any], Command]] = None,
        *,
        config: Optional[Dict[str, Any]] = None,
        thread_id: Optional[str] = None,
        stream_mode: Union[str, List[str]] = "values",
        **overrides: Any,
    ):
        """Stream graph execution synchronously with dynamic input."""
        graph_input = self.build_input(inputs, **overrides)
        run_config = self.build_config(config, thread_id=thread_id)
        return self.graph.stream(graph_input, run_config, stream_mode=stream_mode)

    async def astream(
        self,
        inputs: Optional[Union[Mapping[str, Any], Command]] = None,
        *,
        config: Optional[Dict[str, Any]] = None,
        thread_id: Optional[str] = None,
        stream_mode: Union[str, List[str]] = "values",
        **overrides: Any,
    ):
        """Stream graph execution asynchronously with dynamic input."""
        graph_input = self.build_input(inputs, **overrides)
        run_config = self.build_config(config, thread_id=thread_id)
        async for chunk in self.graph.astream(graph_input, run_config, stream_mode=stream_mode):
            yield chunk


def load_agent_config(
    source: Union[str, Path, Mapping[str, Any]],
) -> Tuple[Dict[str, Any], Optional[Path]]:
    """Load an agent network configuration from a mapping, file path, or YAML string."""
    if isinstance(source, Mapping):
        return dict(source), None

    if isinstance(source, (str, Path)):
        if isinstance(source, str) and "\n" in source and not Path(source).exists():
            parsed = yaml.safe_load(source)
            if not isinstance(parsed, dict):
                raise ValueError("Agent YAML configuration must deserialize to a mapping.")
            return parsed, None

        yaml_path = Path(source)
        if not yaml_path.exists():
            raise FileNotFoundError(f"YAML configuration file not found: {yaml_path}")

        with open(yaml_path, "r", encoding="utf-8") as file:
            parsed = yaml.safe_load(file)
        if not isinstance(parsed, dict):
            raise ValueError("Agent YAML configuration must deserialize to a mapping.")
        return parsed, yaml_path

    raise TypeError("source must be a file path, YAML string, or configuration mapping.")


def compile(
    source: Union[str, Path, Mapping[str, Any]],
    *,
    checkpointer: Optional[Any] = None,
    store: Optional[Any] = None,
    ensure_checkpointer: bool = True,
    module_paths: Optional[Sequence[Union[str, Path]]] = None,
    compile_kwargs: Optional[Dict[str, Any]] = None,
) -> CompiledAgentGraph:
    """Compile a declarative agent network spec into a runnable ``CompiledAgentGraph``.

    Args:
        source: Path to a ``.agent.yaml``/``.yaml`` file, a raw YAML string, or a
            parsed configuration dictionary.
        checkpointer: Optional LangGraph checkpointer override.
        store: Optional LangGraph BaseStore override.
        ensure_checkpointer: When True (default), falls back to ``InMemorySaver``
            if no checkpointer is configured so interrupts/resume work out of the box.
        module_paths: Optional extra directories to add to ``sys.path`` for
            resolving companion modules.
        compile_kwargs: Optional keyword arguments forwarded to ``workflow.compile(...)``.
    """
    agent_config, yaml_path = load_agent_config(source)

    search_paths: List[str] = []
    if yaml_path is not None:
        search_paths.append(str(yaml_path.resolve().parent))
    if module_paths:
        search_paths.extend(str(Path(p).resolve()) for p in module_paths)

    for path_entry in search_paths:
        if path_entry not in sys.path:
            sys.path.insert(0, path_entry)

    modules = agent_config.get("modules", {})
    network_nodes = agent_config.get("nodes", [])
    memory_config = agent_config.get("runtime", {}).get("memory", None) or agent_config.get("memory_config", None)
    entry_node = agent_config.get("entry_node", None)
    harness_defaults = agent_config.get("harness_defaults", {})

    network_state = create_states(agent_config.get("state", {}), modules)
    tools = create_tools(agent_config.get("tools", {}), modules)
    agents = create_agents(agent_config.get("agents", {}), tools, harness_defaults=harness_defaults)

    default_checkpointer, default_store = create_memory(memory_config)
    resolved_checkpointer = checkpointer if checkpointer is not None else default_checkpointer
    if resolved_checkpointer is None and ensure_checkpointer:
        # Support __interrupt__ / Command(resume=...) even when runtime.memory is omitted.
        resolved_checkpointer = InMemorySaver()
    resolved_store = store if store is not None else default_store

    workflow = create_graph(
        network_state,
        agents,
        network_nodes,
        memory_config=memory_config,
        tools=tools,
        entry_node=entry_node,
        runtime_config=agent_config.get("runtime", {}),
        evaluator_config=agent_config.get("evaluators", {}),
        modules_config=modules,
    )

    compiled = workflow.compile(
        checkpointer=resolved_checkpointer,
        store=resolved_store,
        **(compile_kwargs or {}),
    )

    return CompiledAgentGraph(
        graph=compiled,
        workflow=workflow,
        state_schema=network_state,
        config=agent_config,
        checkpointer=resolved_checkpointer,
        store=resolved_store,
        tools=tools,
        agents=agents,
        yaml_path=yaml_path,
    )

def print_result(result):
    from pprint import pprint

    print("=" * 80)
    print("PARSED LANGCHAIN / GEMINI EXECUTION TRACE")
    print("=" * 80)

    for i, message in enumerate(result.get("messages", []), 1):
        msg_type = type(message).__name__
        print(f"\n[Message {i}] Type: {msg_type}")
        print("-" * 40)

        # Print main message text content
        content = getattr(message, "content", None)
        if content:
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and "text" in block:
                        print(f"Content:\n{block['text']}")
                    else:
                        pprint(block)
            else:
                print(f"Content:\n{content}")
        else:
            print("Content: <EMPTY>")

        # Print tool call details if present
        tool_calls = getattr(message, "tool_calls", None)
        if tool_calls:
            print("\nTool Calls:")
            pprint(tool_calls)

        # Print tool call ID for ToolMessage
        tool_call_id = getattr(message, "tool_call_id", None)
        if tool_call_id:
            print(f"Tool Call ID Response: {tool_call_id}")

        # Print usage metadata (token counts) if available
        usage = getattr(message, "usage_metadata", None)
        if usage:
            print(f"Token Usage: {usage}")

    # Print remaining key-value pairs in the Result dictionary
    print("\n" + "=" * 80)
    print("OTHER RESULT KEYS")
    print("=" * 80)
    for key, value in result.items():
        if key != "messages":
            print(f"{key}: {value}")

def main():
    parser = argparse.ArgumentParser(description="Meta-Agent Compiler")
    parser.add_argument("file", default=None, help="Path to the agent YAML configuration file", nargs="?")
    args = parser.parse_args()

    if not args.file:
        parser.error("Path to the .agent.yaml configuration file is required.")
    if not args.file.endswith(".agent.yaml"):
        raise ValueError("The configuration file must have a .agent.yaml extension.")

    compiled = compile(args.file)
    compiled.get_graph().print_ascii()

    initial_overrides = {}
    if "resume_file" in getattr(compiled.state_schema, "__annotations__", {}):
        initial_overrides["resume_file"] = "Abrar's Resume"

    def _cli_interrupt_handler(interrupt_info: Any) -> str:
        prompt = interrupt_info.get("prompt") if isinstance(interrupt_info, Mapping) else interrupt_info
        print(f"\n[INTERRUPT DETECTED] Prompt: {prompt}")
        return input(">> Enter response: ")

    result = compiled.run(initial_overrides, on_interrupt=_cli_interrupt_handler)
    print_result(result)
    
if __name__ == "__main__":
    main()
    