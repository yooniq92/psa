#!/usr/bin/env python
"""Test script to examine the trace structure."""

import json
from agents.traced_supervisor import run_supervisor
from utils.tracer import global_tracer


def print_trace_tree(node, indent=0):
    """Pretty print the trace tree structure."""
    prefix = "  " * indent + "├─ " if indent > 0 else ""
    print(f"{prefix}{node['type']}: {node['name']}")

    if 'children' in node:
        for child in node['children']:
            print_trace_tree(child, indent + 1)


def main():
    # Test task
    task = "Check my calendar for tomorrow"

    print(f"\nExecuting task: {task}")
    print("-" * 50)

    # Clear previous traces
    global_tracer.traces.clear()
    global_tracer.current_trace = None
    global_tracer.stack.clear()

    # Run the supervisor
    result = run_supervisor(task)

    # Get the trace
    trace = global_tracer.get_current_trace()

    if trace:
        trace_dict = trace.to_dict()

        print("\nTrace Structure:")
        print("=" * 50)
        print_trace_tree(trace_dict)

        # Save to file for detailed inspection
        with open('trace_output.json', 'w') as f:
            json.dump(trace_dict, f, indent=2)

        print("\n\nFull trace saved to trace_output.json")

        # Count node types
        def count_types(node, counts=None):
            if counts is None:
                counts = {}
            node_type = node['type']
            counts[node_type] = counts.get(node_type, 0) + 1

            if 'children' in node:
                for child in node['children']:
                    count_types(child, counts)
            return counts

        type_counts = count_types(trace_dict)
        print("\nNode Type Counts:")
        for node_type, count in type_counts.items():
            print(f"  {node_type}: {count}")

    print(f"\nResult: {result}")


if __name__ == "__main__":
    main()