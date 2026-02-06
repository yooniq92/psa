"""Flask app with SSE streaming for real-time execution visualization."""

from flask import Flask, render_template, jsonify, request, Response
import json
import queue
import threading
from datetime import datetime
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from agents.traced_supervisor import run_supervisor
# from agents.single_dispatch_supervisor import run_single_dispatch_supervisor
# from agents.advanced_single_dispatch import run_advanced_supervisor
from utils.tracer import global_tracer, ExecutionTracer

app = Flask(__name__)

# Global queue for streaming events
event_queue = queue.Queue()


@app.route('/')
def index():
    """Main visualization page."""
    return render_template('index.html')


@app.route('/execute', methods=['POST'])
def execute():
    """Execute a task and return trace data."""
    data = request.json
    task = data.get('task', '')
    mode = data.get('mode', 'traced')  # 'traced', 'single_dispatch', 'advanced'

    if not task:
        return jsonify({'error': 'No task provided'}), 400

    # Get the tracer instance for Single Dispatch patterns
    tracer = global_tracer

    # Clear previous traces
    global_tracer.traces.clear()
    global_tracer.current_trace = None
    global_tracer.stack.clear()
    tracer.clear()  # Clear for single dispatch tracer too

    try:
        # Only use original traced supervisor
        result = run_supervisor(task)
        trace = global_tracer.get_current_trace()
        trace_data = trace.to_dict() if trace else None

        return jsonify({
            'result': result,
            'trace': trace_data,
            'mode': mode
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/execute-stream', methods=['POST'])
def execute_stream():
    """Execute with SSE streaming for real-time updates."""
    data = request.json
    task = data.get('task', '')
    mode = data.get('mode', 'traced')

    if not task:
        return jsonify({'error': 'No task provided'}), 400

    # Get the tracer instance for Single Dispatch patterns
    tracer = global_tracer

    # Clear previous traces
    global_tracer.traces.clear()
    global_tracer.current_trace = None
    global_tracer.stack.clear()
    tracer.clear()  # Clear for single dispatch tracer too

    # Start execution in background thread - only original supervisor
    def run_and_stream():
        try:
            result = run_supervisor(task)
            event_queue.put({'type': 'complete', 'result': result})
        except Exception as e:
            event_queue.put({'type': 'error', 'error': str(e)})

    thread = threading.Thread(target=run_and_stream)
    thread.start()

    # Get tools for visualization - only original tools
    tools = [
        {'name': 'calendar_assistant', 'description': 'Calendar management'},
        {'name': 'email_assistant', 'description': 'Email management'}
    ]

    return jsonify({'status': 'started', 'tools': tools, 'mode': mode})


@app.route('/stream')
def stream():
    """SSE endpoint for real-time trace updates."""
    def generate():
        while True:
            try:
                # Get current trace state
                trace = global_tracer.get_current_trace()
                if trace:
                    data = json.dumps({'type': 'update', 'trace': trace.to_dict()})
                    yield f"data: {data}\n\n"
                
                # Check for completion
                try:
                    event = event_queue.get_nowait()
                    yield f"data: {json.dumps(event)}\n\n"
                    if event['type'] in ['complete', 'error']:
                        break
                except queue.Empty:
                    pass
                
                import time
                time.sleep(0.3)  # Poll every 300ms
            except GeneratorExit:
                break
    
    return Response(generate(), mimetype='text/event-stream')


@app.route('/trace/<trace_id>')
def get_trace(trace_id):
    """Get detailed trace information."""
    def find_node(node, target_id):
        if node.id == target_id:
            return node
        for child in node.children:
            result = find_node(child, target_id)
            if result:
                return result
        return None

    for trace in global_tracer.traces:
        node = find_node(trace, trace_id)
        if node:
            return jsonify(node.to_dict())

    return jsonify({'error': 'Trace not found'}), 404


if __name__ == '__main__':
    app.run(debug=True, port=5001, threaded=True)