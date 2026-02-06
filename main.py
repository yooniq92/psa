"""Main example using @tool decorated subagents."""

import os
from dotenv import load_dotenv
from agents.supervisor import run_supervisor, create_supervisor

# Load environment variables
load_dotenv()


def simple_demo():
    """Simple demonstration of the multi-agent system."""
    print("\n" + "=" * 60)
    print(" MULTI-AGENT SYSTEM DEMO")
    print("=" * 60)

    examples = [
        "Schedule a team meeting tomorrow at 2pm with john@company.com and sarah@company.com",
        "Draft an email to the team about the upcoming project deadline",
        "Check my calendar for tomorrow and draft an email reminder for the meeting",
        "List all events this week and check my inbox for urgent messages"
    ]

    print("\nRunning examples...\n")

    for i, task in enumerate(examples, 1):
        print(f"{i}. Task: {task}")
        print("   Processing...")

        try:
            result = run_supervisor(task)
            print(f"   Result: {result}\n")
        except Exception as e:
            print(f"   Error: {str(e)}\n")

    print("-" * 60)


def interactive_chat():
    """Interactive chat with the supervisor."""
    print("\n" + "=" * 60)
    print(" INTERACTIVE MULTI-AGENT CHAT")
    print("=" * 60)
    print(" Type 'quit' to exit")
    print("-" * 60)

    # Create supervisor once for the session
    supervisor = create_supervisor()
    messages = []

    while True:
        user_input = input("\nYou: ").strip()

        if user_input.lower() in ['quit', 'exit']:
            print("Goodbye!")
            break

        try:
            # Add user message
            messages.append(("human", user_input))

            # Get response
            response = supervisor.invoke({"messages": messages})

            # Extract output
            if "output" in response:
                output = response["output"]
            elif "messages" in response:
                # Get last AI message
                output = None
                for msg in reversed(response["messages"]):
                    if hasattr(msg, 'type') and msg.type == "ai":
                        output = msg.content
                        break
                if not output:
                    output = "Task completed."
            else:
                output = str(response)

            print(f"\nAssistant: {output}")

            # Add assistant response to history
            messages.append(("ai", output))

            # Keep history manageable
            if len(messages) > 20:
                messages = messages[-20:]

        except Exception as e:
            print(f"\nError: {str(e)}")


def main():
    """Main entry point."""
    print("\n" + "=" * 60)
    print(" LANGCHAIN MULTI-AGENT SYSTEM")
    print("=" * 60)

    # Check for OpenAI API key
    if not os.getenv("OPENAI_API_KEY"):
        print("\n⚠️  ERROR: OpenAI API key not found!")
        print("Please set your OPENAI_API_KEY in the .env file")
        print("\nExample:")
        print("  OPENAI_API_KEY=sk-...")
        return

    while True:
        print("\nSelect mode:")
        print("1. Simple Demo - Run example tasks")
        print("2. Interactive Chat - Chat with the assistant")
        print("0. Exit")

        choice = input("\nChoice: ").strip()

        if choice == '1':
            simple_demo()
        elif choice == '2':
            interactive_chat()
        elif choice == '0':
            print("\nExiting...")
            break
        else:
            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    main()