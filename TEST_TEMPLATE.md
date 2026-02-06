# Agent Trace Debugger - Test Template

## Quick Start
```bash
cd /Users/a10362/Documents/Github/personal-assistant-agents
python visualization/app.py
# Open http://127.0.0.1:5000
```

## Test Sentences

### Calendar Only
```
Check my calendar for tomorrow
Schedule a meeting tomorrow at 2pm with john@company.com
List all events this week
```

### Email Only
```
Draft an email to the team about project deadline
Check my inbox for urgent messages
Send a thank you email to sarah@company.com
```

### Parallel Execution (Both Agents)
These tasks will trigger BOTH calendar_agent AND email_agent simultaneously:
```
Schedule a meeting tomorrow at 2pm and send meeting invites to the team
Check my calendar and also check my inbox for urgent messages
List today's events and draft a summary email to my manager
```

## Source Badges
- **OPENAI**: LLM API calls (GPT-4)
- **LANGGRAPH SUPERVISOR**: Multi-agent orchestration library
- **INTERNAL**: Your project code

## Node Types
- **supervisor**: Main coordinator
- **init**: Agent/workflow initialization
- **llm**: LLM invocation
- **subagent**: Specialized agent execution
- **parallel**: Concurrent execution of multiple agents
