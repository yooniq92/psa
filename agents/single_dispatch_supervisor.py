"""
Single Dispatch Tool Pattern Implementation
하나의 파라미터화된 도구로 여러 서브에이전트를 호출하는 패턴
"""

from typing import Optional, Dict, Any, Literal
from enum import Enum
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage, AIMessage
from utils.callbacks import tracing_callback
from utils.tracer import global_tracer
import json

# 에이전트 타입 정의 (Discovery를 위한 Enum)
class AgentType(str, Enum):
    CALENDAR = "calendar"
    EMAIL = "email"
    RESEARCH = "research"
    WRITER = "writer"
    REVIEWER = "reviewer"

# 에이전트 레지스트리 (동적으로 확장 가능)
AGENT_REGISTRY: Dict[str, dict] = {
    AgentType.CALENDAR: {
        "name": "calendar",
        "description": "Calendar management specialist for scheduling meetings, checking availability, and managing events",
        "capabilities": ["schedule_meeting", "check_availability", "list_events", "reschedule", "cancel_meeting"],
        "model": "gpt-4o-mini",
        "temperature": 0
    },
    AgentType.EMAIL: {
        "name": "email",
        "description": "Email specialist for drafting, sending emails and managing inbox",
        "capabilities": ["draft_email", "send_email", "check_inbox", "search_emails", "manage_drafts"],
        "model": "gpt-4o-mini",
        "temperature": 0.3
    },
    AgentType.RESEARCH: {
        "name": "research",
        "description": "Research specialist for gathering information and fact-finding",
        "capabilities": ["web_search", "data_analysis", "fact_checking", "source_verification"],
        "model": "gpt-4o",
        "temperature": 0.1
    },
    AgentType.WRITER: {
        "name": "writer",
        "description": "Content creation specialist for writing and editing",
        "capabilities": ["create_content", "edit_text", "proofread", "format_document"],
        "model": "gpt-4o",
        "temperature": 0.7
    },
    AgentType.REVIEWER: {
        "name": "reviewer",
        "description": "Review specialist for code review, document review, and quality assurance",
        "capabilities": ["code_review", "document_review", "quality_check", "provide_feedback"],
        "model": "gpt-4o",
        "temperature": 0
    }
}

# 서브에이전트 인스턴스 캐시 (싱글톤 패턴)
_agent_instances: Dict[str, Any] = {}

def _get_or_create_agent(agent_name: str) -> Any:
    """에이전트 인스턴스를 가져오거나 생성 (싱글톤)"""
    if agent_name not in _agent_instances:
        if agent_name not in AGENT_REGISTRY:
            raise ValueError(f"Unknown agent: {agent_name}. Available: {list(AGENT_REGISTRY.keys())}")

        config = AGENT_REGISTRY[agent_name]

        # Import specific tools based on agent type
        tools = []
        if agent_name == AgentType.CALENDAR:
            from tools.calendar_tools import get_calendar_tools
            tools = get_calendar_tools()
        elif agent_name == AgentType.EMAIL:
            from tools.email_tools import get_email_tools
            tools = get_email_tools()
        # Research, Writer, Reviewer는 현재 도구 없이 LLM만 사용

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

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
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