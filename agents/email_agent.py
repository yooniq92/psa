"""Email subagent with @tool decorator and tracing."""

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent

from tools.email_tools import get_email_tools
from utils.tracer import global_tracer
from utils.callbacks import tracing_callback


EMAIL_PROMPT = """You are a specialized email management assistant.

Your responsibilities:
1. Draft professional emails
2. Send email drafts after confirmation
3. Check inbox for new messages
4. Summarize important emails

Use the provided tools to complete tasks."""


_email_agent = None


def _get_email_agent():
    """Get or create the email agent instance."""
    global _email_agent
    if _email_agent is None:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3, callbacks=[tracing_callback])
        tools = get_email_tools()
        _email_agent = create_agent(
            llm,
            tools=tools,
            system_prompt=EMAIL_PROMPT
        )
    return _email_agent


@tool
def email_assistant(task: str) -> str:
    """Email management subagent.
    
    Use for: drafting emails, sending messages, checking inbox.
    
    Args:
        task: The email-related task to perform
    
    Returns:
        Result of the email task
    """
    global_tracer.start_trace(
        name="email_assistant",
        type="subagent",
        input_data={"task": task},
        source="internal",
        description="Email subagent execution"
    )
    
    try:
        agent = _get_email_agent()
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
                output = "Email task completed."
        else:
            output = str(response)
        
        global_tracer.end_trace({"result": output[:200]})
        return output
        
    except Exception as e:
        global_tracer.end_trace({"error": str(e)})
        return f"Email error: {str(e)}"
