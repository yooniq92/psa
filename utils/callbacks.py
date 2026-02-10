"""LangChain callback handler for capturing detailed execution traces."""

from typing import Any, Dict, List, Optional, Union
from uuid import UUID
from datetime import datetime

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult

from utils.tracer import global_tracer, TraceNode


class TracingCallbackHandler(BaseCallbackHandler):
    """Callback handler that captures all LangChain operations into our tracer."""
    
    def __init__(self):
        self.run_map: Dict[UUID, str] = {}  # Maps run_id to trace node id
    
    # ========== LLM Callbacks ==========
    
    def on_llm_start(
        self,
        serialized: Dict[str, Any],
        prompts: List[str],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        """Called when LLM starts."""
        model_name = serialized.get("id", ["unknown"])[-1]
        
        node = global_tracer.start_trace(
            name=f"LLM: {model_name}",
            type="llm",
            input_data={"prompts": prompts[:1] if prompts else []},  # Truncate
            source="openai",
            description=f"LLM call to {model_name}"
        )
        self.run_map[run_id] = node.id
    
    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """Called when LLM ends."""
        output = None
        if response.generations:
            gen = response.generations[0]
            if gen:
                output = {"text": gen[0].text[:500] if gen[0].text else ""}
        
        # Add token usage if available
        if response.llm_output:
            token_usage = response.llm_output.get("token_usage", {})
            if token_usage:
                global_tracer.add_detail("tokens", token_usage)
        
        global_tracer.end_trace(output)
        self.run_map.pop(run_id, None)
    
    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """Called when LLM errors."""
        global_tracer.end_trace({"error": str(error)})
        self.run_map.pop(run_id, None)
    
    # ========== Chat Model Callbacks ==========
    
    def on_chat_model_start(
        self,
        serialized: Dict[str, Any],
        messages: List[List[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        """Called when chat model starts."""
        model_name = kwargs.get("invocation_params", {}).get("model", "gpt-4")
        
        # Extract last message content for input
        last_msg = None
        if messages and messages[0]:
            last_msg = messages[0][-1].content if messages[0][-1].content else ""
            if len(last_msg) > 200:
                last_msg = last_msg[:200] + "..."
        
        node = global_tracer.start_trace(
            name=f"ChatModel: {model_name}",
            type="llm",
            input_data={"last_message": last_msg, "message_count": len(messages[0]) if messages else 0},
            source="openai",
            description=f"Chat model call to {model_name}"
        )
        self.run_map[run_id] = node.id
    
    # ========== Chain Callbacks ==========
    
    def on_chain_start(
        self,
        serialized: Dict[str, Any],
        inputs: Dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        """Called when chain starts."""
        try:
            # Handle None serialized
            if not serialized:
                return

            chain_name = serialized.get("id", ["unknown"])[-1] if isinstance(serialized.get("id"), list) else "unknown"

            # Skip internal chains we don't care about
            if chain_name in ["RunnableSequence", "RunnableParallel", "RunnableLambda"]:
                return

            # Handle None inputs
            if not inputs:
                inputs = {}

            # Simplify input for display
            simplified_input = {}
            if "messages" in inputs:
                msgs = inputs["messages"]
                if msgs:
                    last = msgs[-1] if isinstance(msgs, list) else msgs
                    if hasattr(last, 'content'):
                        simplified_input["last_message"] = str(last.content)[:200]
                    else:
                        simplified_input["input"] = str(last)[:200]
            else:
                simplified_input = {k: str(v)[:100] for k, v in list(inputs.items())[:3]}

            node = global_tracer.start_trace(
                name=chain_name,
                type="chain",
                input_data=simplified_input,
                source="langchain",
                description=f"Chain execution: {chain_name}"
            )
            self.run_map[run_id] = node.id
        except Exception as e:
            print(f"Error in on_chain_start: {e}")
    
    def on_chain_end(
        self,
        outputs: Dict[str, Any],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """Called when chain ends."""
        if run_id not in self.run_map:
            return
            
        # Simplify output
        simplified = {}
        if "messages" in outputs:
            msgs = outputs["messages"]
            if msgs:
                last = msgs[-1] if isinstance(msgs, list) else msgs
                if hasattr(last, 'content'):
                    simplified["response"] = str(last.content)[:300]
        elif outputs:
            for k, v in list(outputs.items())[:2]:
                simplified[k] = str(v)[:200]
        
        global_tracer.end_trace(simplified)
        self.run_map.pop(run_id, None)
    
    def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """Called when chain errors."""
        if run_id in self.run_map:
            global_tracer.end_trace({"error": str(error)})
            self.run_map.pop(run_id, None)
    
    # ========== Tool Callbacks ==========
    
    def on_tool_start(
        self,
        serialized: Dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        """Called when tool starts."""
        tool_name = serialized.get("name", "unknown_tool")
        
        node = global_tracer.start_trace(
            name=f"Tool: {tool_name}",
            type="tool",
            input_data={"input": input_str[:300] if input_str else ""},
            source="internal",
            description=f"Tool execution: {tool_name}"
        )
        self.run_map[run_id] = node.id
    
    def on_tool_end(
        self,
        output: Any,  # Can be str or ToolMessage
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """Called when tool ends."""
        if run_id in self.run_map:
            # Handle both string output and ToolMessage objects
            output_str = ""
            if isinstance(output, str):
                output_str = output
            elif hasattr(output, 'content'):
                output_str = str(output.content)
            else:
                output_str = str(output)

            global_tracer.end_trace({"output": output_str[:500] if output_str else ""})
            self.run_map.pop(run_id, None)
    
    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """Called when tool errors."""
        if run_id in self.run_map:
            global_tracer.end_trace({"error": str(error)})
            self.run_map.pop(run_id, None)
    
    # ========== Agent Callbacks ==========
    
    def on_agent_action(
        self,
        action: Any,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """Called when agent takes an action."""
        tool_name = getattr(action, 'tool', 'unknown')
        tool_input = getattr(action, 'tool_input', {})
        
        global_tracer.start_trace(
            name=f"AgentAction: {tool_name}",
            type="agent_action",
            input_data={"tool": tool_name, "input": str(tool_input)[:200]},
            source="langchain",
            description=f"Agent deciding to use {tool_name}"
        )
    
    def on_agent_finish(
        self,
        finish: Any,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """Called when agent finishes."""
        output = getattr(finish, 'return_values', {})
        global_tracer.end_trace({"output": str(output)[:300]})


# Global callback handler instance
tracing_callback = TracingCallbackHandler()
