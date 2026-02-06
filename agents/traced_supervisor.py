"""Supervisor agent using @tool decorated subagents with tracing."""

from typing import Optional
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage

from agents.calendar_agent import calendar_assistant
from agents.email_agent import email_assistant
from utils.tracer import global_tracer
from utils.callbacks import tracing_callback


SUPERVISOR_PROMPT = """You are a personal assistant supervisor that coordinates specialized agents.

You have access to:
1. calendar_assistant - For scheduling, availability checks, and event management
2. email_assistant - For drafting, sending emails, and inbox management

Your role:
- Analyze user requests and delegate to appropriate specialist agents
- Coordinate between agents when tasks require multiple specialties
- Provide clear summaries of completed actions

For tasks involving BOTH calendar AND email, call both assistants.
Always explain your reasoning before taking action."""


def create_supervisor(llm: Optional[ChatOpenAI] = None):
    """Create supervisor with @tool subagents."""
    if llm is None:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, callbacks=[tracing_callback])

    tools = [calendar_assistant, email_assistant]

    supervisor = create_agent(
        llm,
        tools=tools,
        system_prompt=SUPERVISOR_PROMPT
    )

    return supervisor


def run_supervisor(task: str, llm: Optional[ChatOpenAI] = None) -> str:
    """Run supervisor with full execution tracing."""
    global_tracer.clear()

    global_tracer.start_trace(
        name="Supervisor",
        type="supervisor",
        input_data={"task": task},
        source="internal",
        description="Main supervisor coordinating subagents"
    )

    try:
        supervisor = create_supervisor(llm)

        response = supervisor.invoke(
            {"messages": [HumanMessage(content=task)]},
            config={"callbacks": [tracing_callback]}
        )

        # Extract output
        if "output" in response:
            output = response["output"]
        elif "messages" in response:
            for msg in reversed(response["messages"]):
                if hasattr(msg, 'type') and msg.type == "ai":
                    output = msg.content
                    break
            else:
                output = str(response)
        else:
            output = str(response)

        global_tracer.end_trace({"result": output[:300] if output else "completed"})
        return output

    except Exception as e:
        global_tracer.end_trace({"error": str(e)})
        raise