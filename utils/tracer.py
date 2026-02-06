"""Enhanced execution tracer with code-level debugging capabilities."""

from typing import Any, Dict, List, Optional
from datetime import datetime
from dataclasses import dataclass, field
import json
import uuid
import inspect
import traceback


@dataclass
class TraceNode:
    """Represents a single node in the execution trace with detailed code info."""

    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str = ""
    type: str = ""  # "supervisor", "subagent", "tool", "llm", "init", "parallel"
    
    # Source classification
    source: str = ""  # "internal", "openai", "langchain"
    
    # Code-level details
    module: str = ""
    function: str = ""
    file_path: str = ""
    line_number: int = 0
    
    # Data flow
    input_data: Any = None
    output_data: Any = None
    
    # Timing
    start_time: datetime = field(default_factory=datetime.now)
    end_time: Optional[datetime] = None
    
    # Hierarchy
    children: List['TraceNode'] = field(default_factory=list)
    
    # Additional metadata
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        """Calculate execution duration in milliseconds."""
        if self.end_time:
            return (self.end_time - self.start_time).total_seconds() * 1000
        return 0

    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "id": self.id,
            "name": self.name,
            "type": self.type,
            "source": self.source,
            "module": self.module,
            "function": self.function,
            "file_path": self.file_path,
            "line_number": self.line_number,
            "input": self._serialize_data(self.input_data),
            "output": self._serialize_data(self.output_data),
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "duration_ms": round(self.duration_ms, 2),
            "children": [child.to_dict() for child in self.children],
            "metadata": self.metadata
        }
    
    def _serialize_data(self, data: Any) -> Any:
        """Safely serialize data for JSON output."""
        if data is None:
            return None
        try:
            if isinstance(data, (str, int, float, bool)):
                return data
            if isinstance(data, (list, tuple)):
                return [self._serialize_data(item) for item in data]
            if isinstance(data, dict):
                return {k: self._serialize_data(v) for k, v in data.items()}
            if hasattr(data, '__dict__'):
                return {
                    "_type": type(data).__name__,
                    "_module": type(data).__module__,
                    **{k: self._serialize_data(v) for k, v in data.__dict__.items() 
                       if not k.startswith('_')}
                }
            return str(data)
        except Exception:
            return str(data)


class ExecutionTracer:
    """Enhanced tracer for code-level debugging."""

    def __init__(self):
        self.traces: List[TraceNode] = []
        self.current_trace: Optional[TraceNode] = None
        self.stack: List[TraceNode] = []

    def start_trace(
        self, 
        name: str, 
        type: str, 
        input_data: Any = None,
        caller_frame: int = 1,
        source: str = "",
        **metadata
    ) -> TraceNode:
        """Start a new trace node with code-level details."""
        
        # Extract code location from caller
        frame = inspect.currentframe()
        code_info = self._extract_code_info(frame, caller_frame + 1)
        
        node = TraceNode(
            name=name,
            type=type,
            source=source,
            module=code_info.get("module", ""),
            function=code_info.get("function", ""),
            file_path=code_info.get("file_path", ""),
            line_number=code_info.get("line_number", 0),
            input_data=input_data,
            metadata=metadata
        )

        if self.stack:
            self.stack[-1].children.append(node)
        else:
            self.traces.append(node)
            self.current_trace = node

        self.stack.append(node)
        return node

    def end_trace(self, output_data: Any = None) -> Optional[TraceNode]:
        """End the current trace node."""
        if not self.stack:
            return None

        node = self.stack.pop()
        node.output_data = output_data
        node.end_time = datetime.now()

        return node
    
    def add_detail(self, key: str, value: Any) -> None:
        """Add metadata to current trace node."""
        if self.stack:
            self.stack[-1].metadata[key] = value

    def _extract_code_info(self, frame: Any, depth: int) -> Dict[str, Any]:
        """Extract code location info from stack frame."""
        try:
            for _ in range(depth):
                if frame is not None:
                    frame = frame.f_back
            
            if frame is None:
                return {}
            
            return {
                "module": frame.f_globals.get('__name__', ''),
                "function": frame.f_code.co_name,
                "file_path": frame.f_code.co_filename,
                "line_number": frame.f_lineno
            }
        except Exception:
            return {}
        finally:
            del frame

    def get_current_trace(self) -> Optional[TraceNode]:
        """Get the complete current trace tree."""
        return self.current_trace

    def get_all_traces(self) -> List[TraceNode]:
        """Get all root traces."""
        return self.traces

    def clear(self) -> None:
        """Clear all traces."""
        self.traces.clear()
        self.current_trace = None
        self.stack.clear()

    def get_statistics(self) -> Dict[str, Any]:
        """Calculate aggregate statistics from trace tree."""
        stats = {
            "total_llm_calls": 0,
            "total_subagent_calls": 0,
            "total_tool_calls": 0,
            "total_chain_calls": 0,
            "total_duration_ms": 0,
            "total_tokens": 0,
            "llm_details": []
        }

        def traverse(node):
            if node.type == "llm":
                stats["total_llm_calls"] += 1
                stats["llm_details"].append({
                    "name": node.name,
                    "duration_ms": node.duration_ms,
                    "tokens": node.metadata.get("tokens", {})
                })
                if "tokens" in node.metadata:
                    total = node.metadata["tokens"].get("total_tokens", 0)
                    stats["total_tokens"] += total
            elif node.type == "subagent":
                stats["total_subagent_calls"] += 1
            elif node.type == "tool":
                stats["total_tool_calls"] += 1
            elif node.type == "chain":
                stats["total_chain_calls"] += 1

            for child in node.children:
                traverse(child)

        for trace in self.traces:
            if trace:
                stats["total_duration_ms"] += trace.duration_ms
                traverse(trace)

        return stats

    def export_json(self, filepath: str) -> None:
        """Export traces to JSON file."""
        data = [trace.to_dict() for trace in self.traces]
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)


# Global tracer instance
global_tracer = ExecutionTracer()