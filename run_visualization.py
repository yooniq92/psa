#!/usr/bin/env python
"""Run the visualization server for multi-agent execution traces."""

import sys
import os
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

if __name__ == '__main__':
    print("🚀 Starting Multi-Agent Execution Visualizer...")
    print("📍 Navigate to: http://localhost:5000")
    print("🛑 Press Ctrl+C to stop the server\n")

    from visualization.app import app
    app.run(debug=True, port=5000)