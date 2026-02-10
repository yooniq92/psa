"""
Test script for Single Dispatch Tool Pattern
Single Dispatch Tool 패턴 테스트 및 데모
"""

import sys
from datetime import datetime, timedelta
from agents.single_dispatch_supervisor import run_single_dispatch_supervisor
from agents.advanced_single_dispatch import run_advanced_supervisor
from utils.tracer import ExecutionTracer
import json

def print_section(title: str):
    """Print a formatted section header"""
    print(f"\n{'='*70}")
    print(f"  {title}")
    print('='*70)

def print_result(result: dict, verbose: bool = False):
    """Print formatted result"""
    print(f"\n📝 Output:")
    print(f"{result['output']}")

    if 'statistics' in result:
        stats = result['statistics']
        print(f"\n📊 Performance:")
        print(f"  • Duration: {stats['total_duration_ms']:.0f}ms")
        print(f"  • LLM Calls: {stats['llm_calls']}")
        if stats['llm_calls'] > 0 and 'total_tokens' in stats:
            print(f"  • Total Tokens: {stats['total_tokens']}")

    if verbose and 'trace' in result:
        print(f"\n🔍 Trace Summary:")
        trace = result['trace']
        if trace and 'children' in trace:
            for child in trace['children'][:3]:  # Show first 3 children
                print(f"  • {child['name']} ({child['duration_ms']:.0f}ms)")

def test_basic_single_dispatch():
    """Test basic Single Dispatch Tool pattern"""
    print_section("1️⃣  Basic Single Dispatch Tool Pattern")

    test_cases = [
        {
            "name": "Agent Discovery",
            "query": "What agents are available?",
            "description": "Testing agent listing functionality"
        },
        {
            "name": "Agent Search",
            "query": "Find agents that can help with email",
            "description": "Testing agent search/discovery"
        },
        {
            "name": "Single Agent Task",
            "query": "Use the calendar agent to check my availability tomorrow",
            "description": "Testing single agent dispatch"
        },
        {
            "name": "Multi-Agent Workflow",
            "query": "Schedule a meeting tomorrow at 3pm with the team and draft an email invitation",
            "description": "Testing sequential multi-agent coordination"
        },
        {
            "name": "Complex Research Task",
            "query": "Research the latest developments in AI and write a brief summary",
            "description": "Testing research + writer agent combination"
        }
    ]

    for i, test in enumerate(test_cases, 1):
        print(f"\n📌 Test {i}: {test['name']}")
        print(f"   Query: {test['query']}")
        print(f"   Goal: {test['description']}")

        try:
            result = run_single_dispatch_supervisor(
                test['query'],
                session_id=f"test_basic_{i}"
            )
            print_result(result)

        except Exception as e:
            print(f"   ❌ Error: {str(e)}")

def test_advanced_single_dispatch():
    """Test advanced Single Dispatch with Context Engineering"""
    print_section("2️⃣  Advanced Single Dispatch (Context Engineering)")

    test_cases = [
        {
            "name": "Agent Recommendations",
            "query": "I need to analyze some data and create visualizations",
            "priority": "normal",
            "description": "Testing intelligent agent recommendation"
        },
        {
            "name": "High Priority Task",
            "query": "Schedule an urgent board meeting for tomorrow 10am and notify all stakeholders",
            "priority": "high",
            "description": "Testing priority-based handling"
        },
        {
            "name": "Context Accumulation",
            "query": "Research competitor analysis, then analyze the findings and prepare a report",
            "priority": "normal",
            "description": "Testing context sharing between agents"
        }
    ]

    for i, test in enumerate(test_cases, 1):
        print(f"\n📌 Test {i}: {test['name']}")
        print(f"   Query: {test['query']}")
        print(f"   Priority: {test['priority']}")
        print(f"   Goal: {test['description']}")

        try:
            result = run_advanced_supervisor(
                test['query'],
                priority=test['priority']
            )

            print_result(result)

            # Show shared context if available
            if 'shared_context' in result and result['shared_context']:
                ctx = result['shared_context']
                print(f"\n🔄 Shared Context:")
                if 'accumulated_results' in ctx and ctx['accumulated_results']:
                    print(f"  • Agents Used: {list(ctx['accumulated_results'].keys())}")
                if 'current_priority' in ctx:
                    print(f"  • Priority Level: {ctx['current_priority']}")

        except Exception as e:
            print(f"   ❌ Error: {str(e)}")

def test_pattern_comparison():
    """Compare performance between patterns"""
    print_section("3️⃣  Pattern Comparison")

    # Test the same complex task with different patterns
    complex_task = "Schedule a project review meeting next Friday at 2pm with john@company.com and sarah@company.com, then draft and send meeting invitations with agenda"

    print(f"\n📋 Test Task: {complex_task[:80]}...")

    # Test with basic single dispatch
    print(f"\n\n▶️  Basic Single Dispatch:")
    try:
        start = datetime.now()
        result_basic = run_single_dispatch_supervisor(complex_task, "comparison_basic")
        basic_time = (datetime.now() - start).total_seconds() * 1000

        print(f"   ✅ Completed in {basic_time:.0f}ms")
        print(f"   Agents used: Determined by supervisor")

    except Exception as e:
        print(f"   ❌ Error: {str(e)}")
        basic_time = None

    # Test with advanced single dispatch
    print(f"\n▶️  Advanced Single Dispatch (with Context):")
    try:
        start = datetime.now()
        result_advanced = run_advanced_supervisor(complex_task, "high")
        advanced_time = (datetime.now() - start).total_seconds() * 1000

        print(f"   ✅ Completed in {advanced_time:.0f}ms")
        if 'shared_context' in result_advanced:
            ctx = result_advanced['shared_context']
            if 'accumulated_results' in ctx:
                print(f"   Agents used: {list(ctx['accumulated_results'].keys())}")

    except Exception as e:
        print(f"   ❌ Error: {str(e)}")
        advanced_time = None

    # Compare results
    if basic_time and advanced_time:
        print(f"\n📊 Performance Comparison:")
        print(f"   Basic: {basic_time:.0f}ms")
        print(f"   Advanced: {advanced_time:.0f}ms")
        diff = ((advanced_time - basic_time) / basic_time) * 100
        if diff > 0:
            print(f"   Advanced is {diff:.1f}% slower (due to context processing)")
        else:
            print(f"   Advanced is {abs(diff):.1f}% faster")

def test_registry_expansion():
    """Test dynamic registry expansion"""
    print_section("4️⃣  Dynamic Registry Expansion")

    print("\n📝 Demonstrating how to add new agents dynamically...")

    # Import and modify registry
    from agents.single_dispatch_supervisor import AGENT_REGISTRY, AgentType

    # Add a new agent dynamically
    new_agent = {
        "name": "translator",
        "description": "Language translation specialist",
        "capabilities": ["translate_text", "detect_language", "cultural_adaptation"],
        "model": "gpt-4o",
        "temperature": 0.3
    }

    print(f"\n➕ Adding new agent: {new_agent['name']}")
    AGENT_REGISTRY["translator"] = new_agent

    # Test with the new agent
    test_query = "List all agents including the newly added translator"
    print(f"\n🔍 Testing query: {test_query}")

    try:
        result = run_single_dispatch_supervisor(test_query, "test_expansion")
        print(f"\n📝 Result: {result['output'][:500]}...")

    except Exception as e:
        print(f"❌ Error: {str(e)}")

def main():
    """Run all tests"""
    print("\n" + "="*70)
    print("  SINGLE DISPATCH TOOL PATTERN - TEST SUITE")
    print("  Testing Single Dispatch Tool Pattern Implementation")
    print("="*70)

    # Get execution mode from command line
    import argparse
    parser = argparse.ArgumentParser(description='Test Single Dispatch Tool Pattern')
    parser.add_argument('--mode', choices=['all', 'basic', 'advanced', 'compare', 'expand'],
                       default='all', help='Test mode to run')
    parser.add_argument('--verbose', action='store_true', help='Show detailed output')
    args = parser.parse_args()

    # Initialize tracer
    tracer = ExecutionTracer.get_instance()

    # Run tests based on mode
    if args.mode == 'all':
        test_basic_single_dispatch()
        test_advanced_single_dispatch()
        test_pattern_comparison()
        test_registry_expansion()
    elif args.mode == 'basic':
        test_basic_single_dispatch()
    elif args.mode == 'advanced':
        test_advanced_single_dispatch()
    elif args.mode == 'compare':
        test_pattern_comparison()
    elif args.mode == 'expand':
        test_registry_expansion()

    # Print summary
    print_section("✅ Test Suite Complete")
    stats = tracer.get_statistics()
    print(f"\nOverall Statistics:")
    print(f"  • Total LLM Calls: {stats['llm_calls']}")
    print(f"  • Total Duration: {stats['total_duration_ms']:.0f}ms")
    if stats['llm_calls'] > 0:
        print(f"  • Average Call Time: {stats['total_duration_ms']/stats['llm_calls']:.0f}ms")

    print("\n💡 Key Insights:")
    print("  1. Single Dispatch Tool simplifies agent management")
    print("  2. Registry pattern enables easy agent discovery")
    print("  3. Context Engineering improves agent coordination")
    print("  4. Dynamic expansion supports team collaboration")

if __name__ == "__main__":
    main()