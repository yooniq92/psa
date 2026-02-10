"""Calendar subagent with @tool decorator and tracing."""

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent

from tools.calendar_tools import get_calendar_tools
from utils.tracer import global_tracer
from utils.callbacks import tracing_callback


CALENDAR_PROMPT = """You are a specialized calendar management assistant.

Your responsibilities:
1. Schedule meetings and appointments
2. Check availability before scheduling
3. List upcoming events when asked
4. Manage calendar conflicts

Use the provided tools to complete tasks."""


_calendar_agent = None


def _get_calendar_agent():
    """Get or create the calendar agent instance."""
    global _calendar_agent
    if _calendar_agent is None:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, callbacks=[tracing_callback])
        tools = get_calendar_tools()
        _calendar_agent = create_agent(
            llm,
            tools=tools,
            system_prompt=CALENDAR_PROMPT
        )
    return _calendar_agent


@tool
def calendar_assistant(task: str) -> str:
    """Calendar management subagent.
    
    Use for: scheduling meetings, checking availability, listing events.
    
    Args:
        task: The calendar-related task to perform
    
    Returns:
        Result of the calendar task
    """
    global_tracer.start_trace(
        name="calendar_assistant",
        type="subagent",
        input_data={"task": task},
        source="internal",
        description="Calendar subagent execution"
    )
    
    try:
        agent = _get_calendar_agent()
        response = agent.invoke(
            {"messages": [("human", task)]},
            config={"callbacks": [tracing_callback]}
        )

        if "output" in response:
            output = response["output"]
        elif "messages" in response:
            for msg in reversed(response["messages"]):
                if hasattr(msg, 'type') and msg.type == "ai":
                    output = msg.content
                    break
            else:
                output = "Calendar task completed."
        else:
            output = str(response)
        
        global_tracer.end_trace({"result": output[:200]})
        return output
        
    except Exception as e:
        global_tracer.end_trace({"error": str(e)})
        return f"Calendar error: {str(e)}"
