"""
app.py — Flask/SSE API for SENTRY-DB.

Serves fraud predictions for incoming transactions and streams flagged
alerts to the dashboard in real time, same as the original SENTRY design.
The only change from the original: the model was trained on data that
lived in Databricks Delta Lake instead of a local CSV.
"""

import os
import json
import time
from queue import Queue
from flask import Flask, request, jsonify, Response
from dotenv import load_dotenv
from src.model import FraudScorer

load_dotenv()

app = Flask(__name__)
scorer = FraudScorer(model_path=os.getenv("MODEL_PATH", "data/model.pkl"))

# Simple in-memory queue for SSE alerts (swap for Redis/pubsub in production)
alert_queue: Queue = Queue()


@app.route("/api/score", methods=["POST"])
def score_transaction():
    """
    Score a single transaction.
    Expects JSON body matching the feature columns the model was trained on.
    """
    transaction = request.get_json(force=True)
    result = scorer.score(transaction)

    if result["is_flagged"]:
        alert_queue.put({
            "timestamp": time.time(),
            "transaction": transaction,
            "result": result,
        })

    return jsonify(result)


@app.route("/api/alerts/stream")
def stream_alerts():
    """Server-Sent Events endpoint the dashboard subscribes to for live alerts."""
    def event_stream():
        while True:
            alert = alert_queue.get()  # blocks until a flagged transaction arrives
            yield f"data: {json.dumps(alert)}\n\n"

    return Response(event_stream(), mimetype="text/event-stream")


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": scorer.model is not None})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
