"""
Advanced Single Dispatch with Context Engineering
ToolRuntime과 Command 패턴을 사용한 고급 구현
"""

from typing import Optional, Dict, Any, Annotated, List
from enum import Enum
from dataclasses import dataclass
from datetime import datetime
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, BaseMessage
from langchain_core.tools import InjectedToolCallId
from langgraph.types import Command
from pydantic import BaseModel, Field
from typing_extensions import TypedDict
from utils.callbacks import tracing_callback
from utils.tracer import global_tracer
import json

# ============= State Definitions =============
class SharedContext(TypedDict, total=False):
    """메인 에이전트와 서브에이전트가 공유하는 상태"""
    user_profile: Dict[str, Any]
    project_context: str
    task_history: List[Dict[str, Any]]
    accumulated_results: Dict[str, Any]
    current_priority: str

class CustomState(TypedDict):
    """확장된 에이전트 상태"""
    messages: Annotated[List[BaseMessage], add_messages]
    shared_context: SharedContext
    agent_call_count: int
    execution_metadata: Dict[str, Any]

# ============= Agent Configuration =============
@dataclass
class AgentConfig:
    """에이전트 구성 정보"""
    name: str
    description: str
    capabilities: List[str]
    model: str = "gpt-4o-mini"
    temperature: float = 0
    max_context_length: int = 4000
    requires_context: List[str] = None  # 필요한 컨텍스트 키
    output_format: str = "text"  # text, json, structured

# 향상된 에이전트 레지스트리
ADVANCED_REGISTRY: Dict[str, AgentConfig] = {
    "calendar": AgentConfig(
        name="calendar",
        description="Calendar management specialist for scheduling and time management",
        capabilities=["schedule_meeting", "check_availability", "list_events", "time_conflict_resolution"],
        temperature=0,
        requires_context=["user_profile", "task_history"],
        output_format="structured"
    ),
    "email": AgentConfig(
        name="email",
        description="Email communication specialist",
        capabilities=["draft_email", "send_email", "manage_inbox", "email_templates"],
        temperature=0.3,
        requires_context=["user_profile", "accumulated_results"],
        output_format="text"
    ),
    "research": AgentConfig(
        name="research",
        description="Research and information gathering specialist",
        capabilities=["deep_research", "fact_checking", "source_compilation", "trend_analysis"],
        model="gpt-4o",
        temperature=0.1,
        requires_context=["project_context"],
        output_format="json",
        max_context_length=8000
    ),
    "analyzer": AgentConfig(
        name="analyzer",
        description="Data analysis and insight generation specialist",
        capabilities=["data_analysis", "pattern_recognition", "statistical_analysis", "visualization"],
        model="gpt-4o",
        temperature=0,
        requires_context=["accumulated_results", "task_history"],
        output_format="structured"
    )
}

# ============= Context Processing =============
def prepare_subagent_context(
    agent_config: AgentConfig,
    query: str,
    state: CustomState,
    max_messages: int = 10
) -> List[BaseMessage]:
    """
    서브에이전트를 위한 최적화된 컨텍스트 준비
    """
    context_messages = []

    # 1. Add shared context as system message if required
    if agent_config.requires_context and state.get("shared_context"):
        shared_ctx = state["shared_context"]
        context_parts = []

        for required_key in agent_config.requires_context:
            if required_key in shared_ctx and shared_ctx[required_key]:
                context_parts.append(f"{required_key}: {json.dumps(shared_ctx[required_key])}")

        if context_parts:
            context_msg = HumanMessage(
                content=f"Context Information:\n" + "\n".join(context_parts)
            )
            context_messages.append(context_msg)

    # 2. Filter relevant messages from history
    if "messages" in state:
        # Get last N messages that are relevant
        recent_messages = state["messages"][-max_messages:]

        # Filter based on agent's max context length
        total_length = 0
        filtered_messages = []

        for msg in reversed(recent_messages):
            msg_length = len(str(msg.content))
            if total_length + msg_length < agent_config.max_context_length:
                filtered_messages.insert(0, msg)
                total_length += msg_length
            else:
                break

        context_messages.extend(filtered_messages)

    # 3. Add the current query
    context_messages.append(HumanMessage(content=query))

    return context_messages

def process_subagent_output(
    agent_config: AgentConfig,
    raw_output: str,
    state: CustomState
) -> Dict[str, Any]:
    """
    서브에이전트 출력 처리 및 구조화
    """
    processed = {
        "agent": agent_config.name,
        "timestamp": datetime.now().isoformat(),
        "raw_output": raw_output
    }

    # Output format에 따른 처리
    if agent_config.output_format == "json":
        try:
            # JSON 출력 파싱 시도
            if "```json" in raw_output:
                json_str = raw_output.split("```json")[1].split("```")[0].strip()
            else:
                json_str = raw_output

            processed["structured_data"] = json.loads(json_str)
        except:
            processed["structured_data"] = None

    elif agent_config.output_format == "structured":
        # 구조화된 출력 추출 (예: 캘린더 이벤트)
        if agent_config.name == "calendar":
            # Extract meeting details
            processed["extracted_info"] = {
                "type": "calendar_event",
                "details": extract_calendar_details(raw_output)
            }

    # Update accumulated results
    if "shared_context" in state and "accumulated_results" in state["shared_context"]:
        state["shared_context"]["accumulated_results"][agent_config.name] = processed

    return processed

def extract_calendar_details(text: str) -> Dict[str, Any]:
    """캘린더 관련 정보 추출 (간단한 예시)"""
    details = {
        "has_meeting": "meeting" in text.lower() or "schedule" in text.lower(),
        "has_time": any(time_word in text.lower() for time_word in ["am", "pm", "o'clock", ":", "tomorrow", "today"]),
        "attendees_mentioned": "@" in text or "with" in text.lower()
    }
    return details

# ============= Advanced Tool Implementation =============
class TaskRequest(BaseModel):
    """타입 안전성을 위한 작업 요청 모델"""
    agent_name: str = Field(description="Name of the agent to invoke")
    description: str = Field(description="Task description")
    priority: Optional[str] = Field(default="normal", description="Task priority: low, normal, high")
    require_confirmation: bool = Field(default=False, description="Whether to require confirmation")

@tool
def advanced_task(
    request: TaskRequest,
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    """
    Advanced single dispatch tool with Command pattern.
    Returns a Command object to update the main agent's state.
    """
    tracer = global_tracer

    # Validate agent
    if request.agent_name not in ADVANCED_REGISTRY:
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=f"Error: Unknown agent '{request.agent_name}'",
                        tool_call_id=tool_call_id
                    )
                ]
            }
        )

    agent_config = ADVANCED_REGISTRY[request.agent_name]

    # Get current state (이 부분은 실제로는 runtime에서 가져와야 함)
    # 여기서는 예시를 위해 기본 state 사용
    current_state = {
        "shared_context": {
            "user_profile": {"name": "User", "preferences": {}},
            "project_context": "",
            "task_history": [],
            "accumulated_results": {},
            "current_priority": request.priority
        },
        "messages": [],
        "agent_call_count": 0,
        "execution_metadata": {}
    }

    try:
        # Prepare optimized context
        context_messages = prepare_subagent_context(
            agent_config,
            request.description,
            current_state
        )

        # Create and invoke subagent
        from tools.calendar_tools import get_calendar_tools
        from tools.email_tools import get_email_tools

        tools = []
        if agent_config.name == "calendar":
            tools = get_calendar_tools()
        elif agent_config.name == "email":
            tools = get_email_tools()

        llm = ChatOpenAI(
            model=agent_config.model,
            temperature=agent_config.temperature,
            callbacks=[tracing_callback]
        )

        agent = create_react_agent(
            model=llm,
            tools=tools,
            state_modifier=f"You are a {agent_config.description}. Focus on: {', '.join(agent_config.capabilities)}"
        )

        # Execute with tracing
        with tracer.trace_node(
            name=f"advanced_{agent_config.name}",
            node_type="subagent",
            source="advanced_dispatch"
        ) as node:
            node.input_data = {
                "agent": agent_config.name,
                "task": request.description,
                "priority": request.priority
            }

            response = agent.invoke(
                {"messages": context_messages},
                config={"callbacks": [tracing_callback]}
            )

            # Extract output
            if "messages" in response and response["messages"]:
                raw_output = response["messages"][-1].content
            else:
                raw_output = str(response)

            node.output_data = raw_output

            # Process output
            processed_output = process_subagent_output(
                agent_config,
                raw_output,
                current_state
            )

            # Return Command to update state
            return Command(
                update={
                    "messages": [
                        ToolMessage(
                            content=raw_output,
                            tool_call_id=tool_call_id,
                            additional_kwargs={"processed": processed_output}
                        )
                    ],
                    "shared_context": current_state.get("shared_context", {}),
                    "agent_call_count": current_state.get("agent_call_count", 0) + 1,
                    "execution_metadata": {
                        **current_state.get("execution_metadata", {}),
                        f"{agent_config.name}_last_run": datetime.now().isoformat()
                    }
                }
            )

    except Exception as e:
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=f"Error in {agent_config.name}: {str(e)}",
                        tool_call_id=tool_call_id
                    )
                ]
            }
        )

@tool
def get_agent_recommendations(task_description: str) -> str:
    """
    작업 설명을 분석하여 적합한 에이전트 추천
    """
    recommendations = []

    task_lower = task_description.lower()

    for name, config in ADVANCED_REGISTRY.items():
        score = 0
        reasons = []

        # Check capabilities
        for capability in config.capabilities:
            if any(word in task_lower for word in capability.split('_')):
                score += 10
                reasons.append(f"has capability: {capability}")

        # Check description keywords
        desc_words = config.description.lower().split()
        for word in desc_words:
            if len(word) > 4 and word in task_lower:
                score += 5
                reasons.append(f"keyword match: {word}")

        if score > 0:
            recommendations.append({
                "agent": name,
                "score": score,
                "reasons": reasons,
                "config": config
            })

    # Sort by score
    recommendations.sort(key=lambda x: x["score"], reverse=True)

    if not recommendations:
        return "No specific agent recommendation found. Consider using 'research' for general tasks."

    # Format output
    output = ["Agent Recommendations for your task:\n"]
    for i, rec in enumerate(recommendations[:3], 1):
        output.append(f"{i}. **{rec['agent']}** (score: {rec['score']})")
        output.append(f"   Why: {', '.join(rec['reasons'][:2])}")
        output.append(f"   Capabilities: {', '.join(rec['config'].capabilities[:3])}")
        output.append("")

    return "\n".join(output)

# ============= Supervisor Creation =============
def create_advanced_supervisor():
    """Create an advanced supervisor with context engineering"""

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        callbacks=[tracing_callback]
    )

    tools = [advanced_task, get_agent_recommendations]

    system_prompt = """You are an advanced task coordinator with context-aware subagent management.

## Available Agents:
- calendar: Scheduling and time management
- email: Email communication
- research: Information gathering and analysis
- analyzer: Data analysis and insights

## Context Management:
You maintain shared context across agent calls:
- user_profile: User preferences and information
- project_context: Current project details
- task_history: Previous tasks and results
- accumulated_results: Results from each agent
- current_priority: Task priority level

## How to operate:
1. Use 'get_agent_recommendations' to find the best agent for a task
2. Use 'advanced_task' with TaskRequest to delegate work
3. Chain multiple agents for complex workflows
4. Higher priority tasks should be handled with more care

## Advanced Features:
- Agents receive optimized context based on their requirements
- Results are automatically accumulated and shared
- Use priority levels (low/normal/high) to control execution
- Set require_confirmation=true for critical operations

Remember: Each agent has specific capabilities and context requirements.
Use recommendations to make optimal routing decisions."""

    supervisor = create_react_agent(
        model=llm,
        tools=tools,
        state_modifier=system_prompt
    )

    return supervisor

def run_advanced_supervisor(task: str, priority: str = "normal") -> dict:
    """Run the advanced supervisor"""

    tracer = global_tracer

    with tracer.trace_node(
        name="advanced_supervisor",
        node_type="supervisor",
        source="advanced"
    ) as root:
        root.input_data = {"task": task, "priority": priority}

        supervisor = create_advanced_supervisor()

        # Initialize with shared context
        initial_state = {
            "messages": [HumanMessage(content=task)],
            "shared_context": {
                "current_priority": priority,
                "task_history": [],
                "accumulated_results": {}
            }
        }

        result = supervisor.invoke(
            initial_state,
            config={"callbacks": [tracing_callback]}
        )

        # Extract output
        final_output = result["messages"][-1].content if result.get("messages") else str(result)
        root.output_data = final_output

        return {
            "output": final_output,
            "shared_context": result.get("shared_context", {}),
            "trace": tracer.get_full_trace(),
            "statistics": tracer.get_statistics()
        }

# ============= Test Examples =============
if __name__ == "__main__":
    test_cases = [
        ("Get recommendations for scheduling a meeting", "normal"),
        ("Schedule a high-priority board meeting tomorrow at 2pm and send invitations", "high"),
        ("Research AI trends and analyze the findings", "normal"),
    ]

    for task, priority in test_cases:
        print(f"\n{'='*60}")
        print(f"Task: {task}")
        print(f"Priority: {priority}")
        print('='*60)

        result = run_advanced_supervisor(task, priority)
        print(f"\nResult: {result['output']}")

        if result.get('shared_context'):
            print(f"\nShared Context Updates:")
            ctx = result['shared_context']
            if ctx.get('accumulated_results'):
                print(f"  Accumulated Results: {list(ctx['accumulated_results'].keys())}")
            if ctx.get('current_priority'):
                print(f"  Priority: {ctx['current_priority']}")

        if result.get('statistics'):
            stats = result['statistics']
            print(f"\nExecution Stats:")
            print(f"  Duration: {stats['total_duration_ms']:.0f}ms")
            print(f"  LLM Calls: {stats['llm_calls']}")