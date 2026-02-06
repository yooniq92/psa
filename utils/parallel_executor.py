"""Parallel execution utilities for multi-agent systems."""

import asyncio
from typing import List, Dict, Any, Callable, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from dataclasses import dataclass


@dataclass
class TaskResult:
    """Result from a parallel task execution."""
    task_id: str
    agent_name: str
    result: Any
    execution_time: float
    success: bool
    error: Optional[str] = None


class ParallelExecutor:
    """Execute multiple agent tasks in parallel."""

    def __init__(self, max_workers: int = 5):
        """Initialize parallel executor.

        Args:
            max_workers: Maximum number of parallel workers
        """
        self.max_workers = max_workers

    def execute_parallel(
        self,
        tasks: List[Tuple[str, Callable, Dict[str, Any]]]
    ) -> List[TaskResult]:
        """Execute multiple tasks in parallel.

        Args:
            tasks: List of (task_id, function, kwargs) tuples

        Returns:
            List of TaskResult objects
        """
        results = []

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all tasks
            future_to_task = {}
            for task_id, func, kwargs in tasks:
                future = executor.submit(self._execute_task, func, kwargs)
                future_to_task[future] = (task_id, func.__name__)

            # Collect results as they complete
            for future in as_completed(future_to_task):
                task_id, agent_name = future_to_task[future]
                start_time = time.time()

                try:
                    result = future.result()
                    execution_time = time.time() - start_time

                    results.append(TaskResult(
                        task_id=task_id,
                        agent_name=agent_name,
                        result=result,
                        execution_time=execution_time,
                        success=True
                    ))
                except Exception as e:
                    execution_time = time.time() - start_time

                    results.append(TaskResult(
                        task_id=task_id,
                        agent_name=agent_name,
                        result=None,
                        execution_time=execution_time,
                        success=False,
                        error=str(e)
                    ))

        return results

    def _execute_task(self, func: Callable, kwargs: Dict[str, Any]) -> Any:
        """Execute a single task."""
        return func(**kwargs)

    async def execute_async(
        self,
        tasks: List[Tuple[str, Callable, Dict[str, Any]]]
    ) -> List[TaskResult]:
        """Execute tasks asynchronously.

        Args:
            tasks: List of (task_id, async_function, kwargs) tuples

        Returns:
            List of TaskResult objects
        """
        async_tasks = []

        for task_id, func, kwargs in tasks:
            async_tasks.append(
                self._execute_async_task(task_id, func, kwargs)
            )

        results = await asyncio.gather(*async_tasks, return_exceptions=True)

        task_results = []
        for i, result in enumerate(results):
            task_id = tasks[i][0]
            agent_name = tasks[i][1].__name__

            if isinstance(result, Exception):
                task_results.append(TaskResult(
                    task_id=task_id,
                    agent_name=agent_name,
                    result=None,
                    execution_time=0,
                    success=False,
                    error=str(result)
                ))
            else:
                task_results.append(result)

        return task_results

    async def _execute_async_task(
        self,
        task_id: str,
        func: Callable,
        kwargs: Dict[str, Any]
    ) -> TaskResult:
        """Execute a single async task."""
        start_time = time.time()

        try:
            if asyncio.iscoroutinefunction(func):
                result = await func(**kwargs)
            else:
                # Run sync function in executor
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    None, func, **kwargs
                )

            execution_time = time.time() - start_time

            return TaskResult(
                task_id=task_id,
                agent_name=func.__name__,
                result=result,
                execution_time=execution_time,
                success=True
            )
        except Exception as e:
            execution_time = time.time() - start_time

            return TaskResult(
                task_id=task_id,
                agent_name=func.__name__,
                result=None,
                execution_time=execution_time,
                success=False,
                error=str(e)
            )


class ParallelSupervisor:
    """Supervisor that can execute subagent tasks in parallel."""

    def __init__(self, supervisor_agent, executor: Optional[ParallelExecutor] = None):
        """Initialize parallel supervisor.

        Args:
            supervisor_agent: The supervisor agent instance
            executor: Parallel executor instance
        """
        self.supervisor = supervisor_agent
        self.executor = executor or ParallelExecutor()

    def execute_parallel_tasks(
        self,
        calendar_tasks: List[str] = None,
        email_tasks: List[str] = None
    ) -> Dict[str, List[TaskResult]]:
        """Execute calendar and email tasks in parallel.

        Args:
            calendar_tasks: List of calendar-related tasks
            email_tasks: List of email-related tasks

        Returns:
            Dictionary with results grouped by agent type
        """
        tasks = []

        # Prepare calendar tasks
        if calendar_tasks:
            for i, task in enumerate(calendar_tasks):
                tasks.append((
                    f"calendar_{i}",
                    self.supervisor.calendar_tool.func,
                    {"task": task}
                ))

        # Prepare email tasks
        if email_tasks:
            for i, task in enumerate(email_tasks):
                tasks.append((
                    f"email_{i}",
                    self.supervisor.email_tool.func,
                    {"task": task}
                ))

        # Execute all tasks in parallel
        results = self.executor.execute_parallel(tasks)

        # Group results by type
        grouped_results = {
            "calendar": [r for r in results if r.task_id.startswith("calendar_")],
            "email": [r for r in results if r.task_id.startswith("email_")]
        }

        return grouped_results

    def format_results(self, results: Dict[str, List[TaskResult]]) -> str:
        """Format parallel execution results for display.

        Args:
            results: Grouped task results

        Returns:
            Formatted string representation
        """
        output = []

        for agent_type, task_results in results.items():
            if task_results:
                output.append(f"\\n{agent_type.upper()} AGENT RESULTS:")
                output.append("-" * 40)

                for result in task_results:
                    if result.success:
                        output.append(f"✓ Task {result.task_id}: SUCCESS")
                        output.append(f"  Result: {result.result}")
                        output.append(f"  Time: {result.execution_time:.2f}s")
                    else:
                        output.append(f"✗ Task {result.task_id}: FAILED")
                        output.append(f"  Error: {result.error}")
                    output.append("")

        return "\\n".join(output)