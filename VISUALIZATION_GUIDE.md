# Multi-Agent Execution Visualizer

## Overview
This visualization tool provides a LangSmith-like interface to see how data flows through your multi-agent system, showing exactly what gets passed to each subagent and what gets returned at each step.

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Set up your OpenAI API key:**
   ```bash
   cp .env.example .env
   # Edit .env and add your actual OpenAI API key
   ```

3. **Run the visualization server:**
   ```bash
   python run_visualization.py
   ```

4. **Open your browser:**
   Navigate to http://localhost:5000

## How to Use

1. **Enter a task** in the input field, for example:
   - "Schedule a meeting tomorrow at 2pm and send reminder emails"
   - "Check my calendar for tomorrow and draft an email about availability"
   - "Send a follow-up email about yesterday's meeting"

2. **Click Execute** to run the task through the multi-agent system

3. **View the execution trace:**
   - **Purple nodes** (👑): Supervisor agent
   - **Pink nodes** (🤖): Subagents (Calendar/Email assistants)
   - **Blue nodes** (🔧): Individual tools

4. **Click any node** to see details:
   - Input data passed to the node
   - Output data returned from the node
   - Execution duration
   - Additional metadata

5. **Check statistics:**
   - Total nodes executed
   - Total execution time
   - Number of agents called
   - Number of tools used

## Architecture

```
User Task
    ↓
Supervisor (Coordinates)
    ↓
Subagents (Calendar/Email)
    ↓
Tools (schedule_meeting, draft_email, etc.)
```

## Trace Data Structure

Each node in the trace contains:
- `name`: The component name
- `type`: supervisor/subagent/tool
- `input`: Data passed into the component
- `output`: Data returned from the component
- `duration`: Execution time in seconds
- `children`: Nested components called

## Troubleshooting

If the server doesn't start:
- Make sure you have Flask installed: `pip install flask`
- Check that port 5000 is available
- Ensure your .env file contains a valid OpenAI API key

If tasks fail to execute:
- Verify your OpenAI API key is valid
- Check the console for error messages
- Ensure all dependencies are installed

## Example Tasks to Try

1. **Calendar Management:**
   - "Schedule a team meeting for next Monday at 10am"
   - "Check my availability for tomorrow afternoon"
   - "Add a dentist appointment next week"

2. **Email Management:**
   - "Draft an email to john@example.com about project updates"
   - "Send meeting invites to the team"
   - "Write a follow-up email about yesterday's discussion"

3. **Combined Tasks:**
   - "Schedule a meeting and send email invitations"
   - "Check my calendar and draft a status update email"
   - "Find available slots and prepare meeting requests"