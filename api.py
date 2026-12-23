from flask import Flask, request, jsonify
from werkzeug.exceptions import HTTPException
from agent import CodebaseNotReadyError, run_agent
import hmac
import os

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024

@app.before_request
def require_token():
    if request.endpoint == "health":
        return

    expected = os.getenv("API_TOKEN")
    if not expected:
        return jsonify({"error": "Server is missing the API_TOKEN setting"}), 503

    provided = request.headers.get("Authorization", "")
    if not hmac.compare_digest(provided.encode(), f"Bearer {expected}".encode()):
        return jsonify({"error": "Unauthorized"}), 401

@app.errorhandler(HTTPException)
def handle_http_error(error):
    return jsonify({"error": error.description}), error.code

@app.errorhandler(CodebaseNotReadyError)
def handle_codebase_not_ready(error):
    return jsonify({"error": str(error)}), 409

@app.errorhandler(Exception)
def handle_unexpected_error(error):
    # Details stay in the log: they can include file contents or remote URLs.
    app.logger.exception("Request failed")
    return jsonify({"error": "The agent failed. See the server log for details."}), 500

@app.route('/health')
def health():
    return jsonify({"status": "ok"})

@app.route('/api/run', methods=['POST'])
def run_engine():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "The body must be a JSON object, sent with Content-Type: application/json"}), 400

    query = data.get('query')
    context = data.get('context') or ""

    if not query:
        return jsonify({"error": "Missing required parameter: query"}), 400
    if not isinstance(query, str) or not isinstance(context, str):
        return jsonify({"error": "query and context must be strings"}), 400

    return jsonify(run_agent(query, context))

if __name__ == '__main__':
    app.run(host=os.getenv('API_HOST', '127.0.0.1'), port=5000)
