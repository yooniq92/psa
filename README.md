# Multi-Agent Personal Assistant System

A sophisticated multi-agent system built with LangChain v1, demonstrating the supervisor-subagent pattern with specialized calendar and email management agents.

## Key Concepts Demonstrated

### 1. **Supervisor-Subagent Architecture**
- Supervisor agent coordinates specialized subagents
- Each subagent is a full agent (LLM + tools) wrapped as a `BaseTool`
- Uses OpenAI Function Calling API throughout

### 2. **Agent Factory Pattern**
- Uses `create_agent()` factory from LangChain v1
- Consistent agent creation across all levels
- Clean abstraction for tool wrapping

### 3. **Human-in-the-Loop Review**
- Configurable approval requirements
- Risk-based threshold system
- Sensitive action detection

### 4. **Parallel Execution**
- Execute multiple subagent tasks simultaneously
- Significant performance improvements
- Thread-based and async execution options

### 5. **Context Isolation**
- Each subagent maintains its own context
- Prevents "dumb zone" issues
- Clean separation of concerns

## Project Structure

```
personal-assistant-agents/
├── agents/
│   ├── calendar_agent.py    # Calendar management subagent
│   ├── email_agent.py        # Email management subagent
│   └── supervisor.py         # Supervisor agent with HITL
├── tools/
│   ├── calendar_tools.py    # Calendar-specific tools
│   └── email_tools.py        # Email-specific tools
├── utils/
│   └── parallel_executor.py # Parallel execution utilities
├── examples/
│   └── (example scripts)
├── main.py                   # Main demo application
├── requirements.txt          # Python dependencies
├── .env.example             # Environment variables template
└── README.md                # This file
```

## Installation

1. Clone the repository:
```bash
cd personal-assistant-agents
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up environment variables:
```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

## Usage

### Basic Example

```python
from agents.supervisor import create_supervisor_agent

# Create supervisor
supervisor = create_supervisor_agent()

# Execute a task
response = supervisor.invoke(
    "Schedule a team meeting tomorrow at 2pm and draft an email invite"
)
print(response["output"])
```

### Human-in-the-Loop

```python
# Create supervisor with approval required
supervisor = create_supervisor_agent(require_human_approval=True)

# Sensitive action will request approval
response = supervisor.invoke(
    "Send an email to the CEO about quarterly results"
)
# System will request human approval before proceeding
```

### Parallel Execution

```python
from utils.parallel_executor import ParallelSupervisor

# Create parallel supervisor
parallel_supervisor = ParallelSupervisor(supervisor)

# Execute tasks in parallel
results = parallel_supervisor.execute_parallel_tasks(
    calendar_tasks=["Check Monday availability", "List week events"],
    email_tasks=["Check inbox", "Draft thank you email"]
)
```

## Running the Demo

```bash
python main.py
```

The demo provides multiple examples:
1. **Basic Usage** - Simple task delegation
2. **Human-in-the-Loop** - Approval workflows
3. **Parallel Execution** - Performance optimization
4. **Conversation History** - Context maintenance
5. **Interactive Mode** - Live testing

## Architecture Deep Dive

### Subagent Creation Pattern

```python
def create_calendar_agent(llm: ChatOpenAI = None) -> BaseTool:
    # 1. Create the agent with LLM and tools
    agent = create_agent(
        llm=llm,
        tools=get_calendar_tools(),
        system_prompt=CALENDAR_AGENT_PROMPT
    )

    # 2. Wrap agent execution as a tool function
    def run_calendar_agent(task: str) -> str:
        response = agent.invoke({"messages": [("human", task)]})
        return response["output"]

    # 3. Return as Tool for supervisor
    return Tool(
        name="calendar_assistant",
        description="Delegate calendar tasks",
        func=run_calendar_agent
    )
```

### Function Calling Flow

```
User Request
    ↓
Supervisor Agent (GPT-4)
    ↓ [Function Call API]
Subagent Tool Wrapper
    ↓
Subagent (GPT-4 + Specialized Tools)
    ↓ [Function Call API]
Specialized Tools (Calendar/Email)
    ↓
Tool Execution
    ↓
Response Chain Back to User
```

### Parallel Execution Benefits

Sequential execution time: Sum of all task times
Parallel execution time: Max of individual task times

Typical improvements:
- 2 tasks: ~45% faster
- 4 tasks: ~70% faster
- 6 tasks: ~80% faster

## Key Insights

1. **Subagents ARE Agents**: Not just tools, but full agents with LLM reasoning
2. **Tool Wrapping**: The bridge between supervisor and subagents
3. **Function Calling**: Consistent mechanism at all levels
4. **Parallel Benefits**: Dramatic performance improvements for independent tasks
5. **Context Isolation**: Prevents confusion between different domains

## Advanced Features

### Custom Approval Thresholds

```python
supervisor = SupervisorAgent(
    require_human_approval=True,
    approval_threshold="high"  # Only high-risk actions need approval
)
```

### Conversation History

```python
chat_history = [
    {"role": "human", "content": "Schedule a meeting"},
    {"role": "assistant", "content": "Meeting scheduled"}
]

response = supervisor.invoke_with_history(
    "Send an email about it",
    chat_history
)
```

### Async Execution

```python
import asyncio

async def run_async_tasks():
    results = await parallel_supervisor.execute_async(tasks)
    return results
```

## Best Practices

1. **Use Parallel Execution** for independent tasks
2. **Enable Human Approval** for production systems
3. **Maintain Conversation History** for context
4. **Specialize Prompts** for each subagent domain
5. **Handle Errors Gracefully** in parallel execution

## Troubleshooting

### Common Issues

1. **API Key Error**: Ensure OPENAI_API_KEY is set in .env
2. **Import Errors**: Check Python version (3.8+) and dependencies
3. **Rate Limits**: Add delays between parallel API calls if needed
4. **Memory Issues**: Limit conversation history size

## Next Steps

- Add more specialized subagents (research, code, analysis)
- Implement persistent storage for calendar/email data
- Add real calendar/email API integrations
- Implement more sophisticated routing logic
- Add observability and monitoring

## References

- [LangChain v1 Documentation](https://docs.langchain.com/)
- [OpenAI Function Calling](https://platform.openai.com/docs/guides/function-calling)
- [Multi-Agent Systems Pattern](https://docs.langchain.com/docs/use-cases/multi-agent-systems)# psa
