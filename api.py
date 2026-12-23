from flask import Flask, request, jsonify
from agent import run_agent
import hmac
import json
import os

app = Flask(__name__)

@app.before_request
def require_token():
    expected = os.getenv("API_TOKEN")
    if not expected:
        return jsonify({"error": "Server is missing the API_TOKEN setting"}), 503

    provided = request.headers.get("Authorization", "")
    if not hmac.compare_digest(provided.encode(), f"Bearer {expected}".encode()):
        return jsonify({"error": "Unauthorized"}), 401

@app.route('/api/run', methods=['POST'])
def run_engine():
    data = json.loads(request.data)
    print(data)
    query = data.get('query')
    context = data.get('context')

    if not query:
        return jsonify({"error": "Missing required parameter: query"}), 400

    # Run the agent with the provided query and context
    result = run_agent(query,context)

    return jsonify(result)

if __name__ == '__main__':
    app.run(host=os.getenv('API_HOST', '127.0.0.1'), port=5000)
