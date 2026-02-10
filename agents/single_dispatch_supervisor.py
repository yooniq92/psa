"""
Single Dispatch Tool Pattern Implementation
하나의 파라미터화된 도구로 여러 서브에이전트를 호출하는 패턴

설정은 config/agents.yaml에서 로드됩니다.
"""

from typing import Optional, Dict, Any
from importlib import import_module
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage, AIMessage
from utils.callbacks import tracing_callback
from utils.tracer import global_tracer
from config import get_agent_registry, get_supervisor_config

# 설정 파일에서 에이전트 레지스트리 로드
AGENT_REGISTRY: Dict[str, dict] = get_agent_registry()

# 서브에이전트 인스턴스 캐시 (싱글톤 패턴)
_agent_instances: Dict[str, Any] = {}


def _load_tools(tools_module: Optional[str], tools_function: Optional[str]) -> list:
    """동적으로 도구 모듈을 로드합니다."""
    if not tools_module or not tools_function:
        return []
    
    try:
        module = import_module(tools_module)
        get_tools_func = getattr(module, tools_function)
        return get_tools_func()
    except (ImportError, AttributeError) as e:
        print(f"Warning: Failed to load tools from {tools_module}.{tools_function}: {e}")
        return []


def _get_or_create_agent(agent_name: str) -> Any:
    """에이전트 인스턴스를 가져오거나 생성 (싱글톤)"""
    if agent_name not in _agent_instances:
        if agent_name not in AGENT_REGISTRY:
            raise ValueError(f"Unknown agent: {agent_name}. Available: {list(AGENT_REGISTRY.keys())}")

        config = AGENT_REGISTRY[agent_name]

        # 동적으로 도구 로드
        tools = _load_tools(
            config.get("tools_module"),
            config.get("tools_function")
        )

        # Create agent with specific configuration
        llm = ChatOpenAI(
            model=config["model"],
            temperature=config["temperature"],
            callbacks=[tracing_callback]
        )

        system_prompt = f"""You are a {config['description']}.
Your capabilities include: {', '.join(config['capabilities'])}.
Focus on your specialized area and provide detailed, accurate responses."""

        _agent_instances[agent_name] = create_react_agent(
            model=llm,
            tools=tools,
            state_modifier=system_prompt
        )

    return _agent_instances[agent_name]


def clear_agent_cache():
    """에이전트 캐시를 초기화합니다. 설정 변경 후 호출하세요."""
    global _agent_instances, AGENT_REGISTRY
    _agent_instances.clear()
    # 설정 다시 로드
    from config import reload_config
    reload_config()
    AGENT_REGISTRY = get_agent_registry()


@tool
def task(agent_name: str, description: str) -> str:
    """Launch an ephemeral subagent for a specific task.

    Available agents:
    - calendar: Calendar management (scheduling, availability check, event listing)
    - email: Email management (drafting, sending, inbox management)
    - research: Research and fact-finding (information gathering, verification)
    - writer: Content creation and editing (writing, proofreading, formatting)
    - reviewer: Review and quality assurance (code review, document review)

    Args:
        agent_name: Name of the agent to invoke (see available agents above)
        description: Detailed description of the task to be performed

    Returns:
        The result from the selected subagent
    """
    # Validate agent name
    if agent_name not in AGENT_REGISTRY:
        available = ", ".join(AGENT_REGISTRY.keys())
        return f"Error: Unknown agent '{agent_name}'. Available agents: {available}"

    # Get or create agent instance
    try:
        agent = _get_or_create_agent(agent_name)

        # Create subagent trace node
        trace_node = global_tracer.start_trace(
            name=f"subagent_{agent_name}",
            type="subagent",
            input_data={"agent": agent_name, "task": description},
            source="single_dispatch"
        )

        # Invoke the subagent
        response = agent.invoke(
            {"messages": [HumanMessage(content=description)]},
            config={"callbacks": [tracing_callback]}
        )

        # Extract output
        if "messages" in response and response["messages"]:
            output = response["messages"][-1].content
        elif "output" in response:
            output = response["output"]
        else:
            output = str(response)

        global_tracer.end_trace(output_data=output)
        return output

    except Exception as e:
        return f"Error executing {agent_name} agent: {str(e)}"


@tool
def list_agents() -> str:
    """List all available agents and their capabilities.

    Returns:
        A formatted list of available agents with descriptions and capabilities.
    """
    agents_info = []
    for name, config in AGENT_REGISTRY.items():
        info = f"• **{name}**: {config['description']}\n"
        info += f"  Capabilities: {', '.join(config['capabilities'])}\n"
        info += f"  Model: {config['model']} (temp={config['temperature']})"
        agents_info.append(info)

    return "Available Agents:\n\n" + "\n\n".join(agents_info)


@tool
def search_agents(capability: str) -> str:
    """Search for agents that have a specific capability.

    Args:
        capability: The capability to search for (e.g., "schedule", "email", "review")

    Returns:
        Agents that match the capability search.
    """
    matching_agents = []
    search_term = capability.lower()

    for name, config in AGENT_REGISTRY.items():
        # Check in description
        if search_term in config['description'].lower():
            matching_agents.append((name, config, "description"))
            continue

        # Check in capabilities
        for cap in config['capabilities']:
            if search_term in cap.lower():
                matching_agents.append((name, config, f"capability: {cap}"))
                break

    if not matching_agents:
        return f"No agents found with capability matching '{capability}'"

    results = [f"Agents matching '{capability}':\n"]
    for name, config, match_type in matching_agents:
        results.append(f"• **{name}** (matched in {match_type})")
        results.append(f"  {config['description']}")

    return "\n".join(results)


def create_single_dispatch_supervisor():
    """Create a supervisor that uses single dispatch tool pattern"""

    # 설정에서 supervisor 모델 정보 로드
    supervisor_config = get_supervisor_config()

    llm = ChatOpenAI(
        model=supervisor_config.model,
        temperature=supervisor_config.temperature,
        callbacks=[tracing_callback]
    )

    # Discovery tools + main task tool
    tools = [task, list_agents, search_agents]

    # System prompt with agent registry information
    available_agents = ", ".join([f"{name} ({cfg['description'][:50]}...)"
                                   for name, cfg in AGENT_REGISTRY.items()])

    system_prompt = f"""You are a task coordinator using specialized subagents.

## Available Agents:
{available_agents}

## How to use:
1. Use 'list_agents' to see all available agents and their capabilities
2. Use 'search_agents' to find agents for specific capabilities
3. Use 'task' tool with agent_name and description to delegate work

## Guidelines:
- Analyze the user's request to determine which agent(s) to use
- You can use multiple agents sequentially for complex tasks
- Provide clear, specific task descriptions to subagents
- If unsure which agent to use, check with list_agents or search_agents first

## Example workflow:
- User asks to "schedule a meeting and send invites"
  → Use task(agent_name="calendar", description="Schedule meeting...")
  → Use task(agent_name="email", description="Draft invitation email...")
"""

    supervisor = create_react_agent(
        model=llm,
        tools=tools,
        state_modifier=system_prompt
    )

    return supervisor


def run_single_dispatch_supervisor(task_description: str,
                                   session_id: Optional[str] = None) -> dict:
    """Run the single dispatch supervisor with tracing"""

    global_tracer.clear()

    # Start main trace
    root_node = global_tracer.start_trace(
        name="single_dispatch_supervisor",
        type="supervisor",
        input_data=task_description,
        source="single_dispatch"
    )

    try:
        # Create and run supervisor
        supervisor = create_single_dispatch_supervisor()

        result = supervisor.invoke(
            {"messages": [HumanMessage(content=task_description)]},
            config={"callbacks": [tracing_callback]}
        )

        # Extract final output
        if "messages" in result and result["messages"]:
            final_output = result["messages"][-1].content
        else:
            final_output = str(result)

        global_tracer.end_trace(output_data=final_output)

        # Get execution statistics
        stats = global_tracer.get_statistics()

        # Get the current trace
        trace = global_tracer.get_current_trace()

        return {
            "output": final_output,
            "trace": trace.to_dict() if trace else None,
            "statistics": stats
        }

    except Exception as e:
        global_tracer.add_detail("error", str(e))
        global_tracer.end_trace(output_data={"error": str(e)})
        raise


# Example usage
if __name__ == "__main__":
    import asyncio

    # Test queries
    test_queries = [
        "List all available agents",
        "Find agents that can help with scheduling",
        "Schedule a team meeting tomorrow at 2pm and draft an email invitation",
        "Research the latest AI trends and write a summary",
    ]

    for query in test_queries:
        print(f"\n{'='*50}")
        print(f"Query: {query}")
        print('='*50)

        result = run_single_dispatch_supervisor(query)
        print(f"Result: {result['output']}")

        if 'statistics' in result:
            stats = result['statistics']
            print(f"\nStatistics:")
            print(f"  Total duration: {stats['total_duration_ms']:.0f}ms")
            print(f"  LLM calls: {stats['llm_calls']}")
            if stats['llm_calls'] > 0:
                print(f"  Tokens: {stats['total_tokens']}")
