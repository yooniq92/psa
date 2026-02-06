"""Supervisor agent with true parallel execution using ThreadPoolExecutor."""

from typing import Optional, List, Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage

from agents.calendar_agent import calendar_assistant
from agents.email_agent import email_assistant
from utils.tracer import global_tracer
from utils.callbacks import tracing_callback


ANALYSIS_PROMPT = """Analyze this user request and determine which agents to call:

User request: {task}

Available agents:
1. calendar_assistant - For scheduling, availability checks, and event management
2. email_assistant - For drafting, sending emails, and inbox management

Return your analysis in this format:
AGENTS_NEEDED: [list the agent names needed]
CALENDAR_TASK: [specific task for calendar agent, or NONE]
EMAIL_TASK: [specific task for email agent, or NONE]

Be specific about what each agent should do."""


def analyze_task(task: str, llm: ChatOpenAI) -> Dict[str, Any]:
    """Analyze task to determine which agents to call."""
    prompt = ANALYSIS_PROMPT.format(task=task)
    response = llm.invoke([HumanMessage(content=prompt)])

    # Parse the response
    lines = response.content.split('\n')
    result = {
        'agents_needed': [],
        'calendar_task': None,
        'email_task': None
    }

    for line in lines:
        if 'AGENTS_NEEDED:' in line:
            agents = line.split(':', 1)[1].strip().strip('[]')
            if 'calendar' in agents.lower():
                result['agents_needed'].append('calendar')
            if 'email' in agents.lower():
                result['agents_needed'].append('email')
        elif 'CALENDAR_TASK:' in line:
            task_str = line.split(':', 1)[1].strip()
            if task_str != 'NONE':
                result['calendar_task'] = task_str
        elif 'EMAIL_TASK:' in line:
            task_str = line.split(':', 1)[1].strip()
            if task_str != 'NONE':
                result['email_task'] = task_str

    return result


def execute_parallel_tasks(tasks: List[tuple]) -> Dict[str, Any]:
    """Execute multiple agent tasks in parallel."""
    import time as time_module
    import threading
    results = {}
    results_lock = threading.Lock()

    # Start parallel trace group
    parallel_node = global_tracer.start_trace(
        name="Parallel Execution",
        type="parallel_group",
        input_data={"tasks": [t[0] for t in tasks]},
        source="internal",
        description="Executing agents in parallel"
    )

    print(f"\n[PARALLEL] Starting parallel execution with {len(tasks)} tasks")
    start_time = time_module.time()

    # Function to run in each thread with its own trace
    def run_agent_task(agent_name, agent_func, task_str):
        try:
            # Each parallel task starts its own trace as child of parallel_group
            print(f"[PARALLEL] Thread starting for {agent_name}: {task_str}")
            result = agent_func(task_str)

            with results_lock:
                results[agent_name] = result
                print(f"[PARALLEL] Thread completed {agent_name}: {result[:100] if isinstance(result, str) else result}")
        except Exception as e:
            with results_lock:
                results[agent_name] = f"Error: {str(e)}"
                print(f"[PARALLEL] Thread error in {agent_name}: {str(e)}")

    # Start all threads
    threads = []
    for agent_name, agent_func, task_str in tasks:
        print(f"[PARALLEL] Creating thread for {agent_name}: {task_str}")
        thread = threading.Thread(
            target=run_agent_task,
            args=(agent_name, agent_func, task_str)
        )
        thread.start()
        threads.append(thread)

    # Wait for all threads to complete
    for thread in threads:
        thread.join()

    end_time = time_module.time()
    print(f"[PARALLEL] All tasks completed in {end_time - start_time:.2f} seconds")

    global_tracer.end_trace({"parallel_results": f"Completed {len(results)} tasks"})
    return results


def run_parallel_supervisor(task: str, llm: Optional[ChatOpenAI] = None) -> str:
    """Run supervisor with true parallel execution."""
    global_tracer.clear()

    global_tracer.start_trace(
        name="Parallel Supervisor",
        type="supervisor",
        input_data={"task": task},
        source="internal",
        description="Supervisor with parallel agent execution"
    )

    try:
        if llm is None:
            llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, callbacks=[tracing_callback])

        # Analyze the task to determine what agents to call
        global_tracer.start_trace(
            name="Task Analysis",
            type="llm",
            input_data={"task": task},
            source="openai",
            description="Analyzing which agents to call"
        )

        analysis = analyze_task(task, llm)
        global_tracer.end_trace({"analysis": analysis})

        # Prepare tasks for parallel execution
        tasks = []
        if analysis['calendar_task']:
            tasks.append(("calendar", calendar_assistant, analysis['calendar_task']))
        if analysis['email_task']:
            tasks.append(("email", email_assistant, analysis['email_task']))

        # Execute in parallel if multiple tasks
        if len(tasks) > 1:
            print(f"Executing {len(tasks)} tasks in PARALLEL")
            results = execute_parallel_tasks(tasks)
        elif len(tasks) == 1:
            # Single task, execute normally
            agent_name, agent_func, task_str = tasks[0]
            results = {agent_name: agent_func(task_str)}
        else:
            results = {}

        # Combine results
        global_tracer.start_trace(
            name="Combine Results",
            type="llm",
            input_data={"results": results},
            source="openai",
            description="Combining parallel results"
        )

        combined_prompt = f"""Based on these parallel execution results, provide a unified response to the user:

Original request: {task}

Results:
{results}

Provide a clear, concise summary of what was accomplished."""

        final_response = llm.invoke([HumanMessage(content=combined_prompt)])
        output = final_response.content

        global_tracer.end_trace({"final_response": output[:300]})
        global_tracer.end_trace({"result": output[:300] if output else "completed"})

        return output

    except Exception as e:
        global_tracer.end_trace({"error": str(e)})
        raise