import json
import os
from dataclasses import asdict
from flask import Flask, jsonify, render_template_string, request
from agent_core import SupportTriageAgent

app = Flask(__name__)

LOG_PATH = "/tmp/agent_memory.json" if os.environ.get("VERCEL") else "agent_memory.json"
agent = SupportTriageAgent(log_file=LOG_PATH)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Autonomous NLP Triage AI Agent</title>
  <style>
    :root { --bg: #0f172a; --card: #1e293b; --border: #334155; --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8; }
    * { box-sizing: border-box; font-family: system-ui, -apple-system, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); padding: 24px; }
    .container { max-width: 920px; margin: 0 auto; }
    h1 { font-size: 1.5rem; margin: 0 0 6px; }
    .sub { color: var(--muted); font-size: 0.9rem; margin-bottom: 20px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 18px; margin-bottom: 16px; }
    textarea { width: 100%; min-height: 110px; background: #0f172a; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 12px; font-size: 0.95rem; resize: vertical; }
    .row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; align-items: center; }
    button { background: var(--accent); color: #0f172a; border: none; border-radius: 6px; padding: 9px 16px; font-weight: 600; cursor: pointer; }
    button.secondary { background: #334155; color: var(--text); font-weight: 500; font-size: 0.85rem; }
    button:disabled { opacity: 0.6; cursor: not-allowed; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 14px; }
    .metric { background: #0f172a; border: 1px solid var(--border); border-radius: 6px; padding: 10px 12px; }
    .metric span { display: block; font-size: 0.75rem; color: var(--muted); text-transform: uppercase; }
    .metric strong { font-size: 1rem; color: var(--accent); }
    pre { background: #0f172a; border: 1px solid var(--border); border-radius: 6px; padding: 12px; overflow-x: auto; font-size: 0.85rem; white-space: pre-wrap; margin: 6px 0 14px; }
    .trace { border-left: 3px solid var(--accent); padding: 6px 12px; margin-bottom: 8px; background: #0f172a; font-size: 0.85rem; }
    .hidden { display: none; }
  </style>
</head>
<body>
  <div class="container">
    <h1>Autonomous NLP Triage AI Agent</h1>
    <div class="sub">Perceive → Decide → Act → Observe Support & Moderation Pipeline</div>

    <div class="card">
      <textarea id="ticketInput" placeholder="Enter incoming support ticket, bug report, billing escalation, or user message..."></textarea>
      <div class="row">
        <button id="runBtn" onclick="runTriage()">Run Triage Agent</button>
        <button class="secondary" onclick="setSample('URGENT: Double charged $249.99 on invoice #INV-88412! Fix this immediately or I am filing a chargeback. Contact: alex@example.com')">Billing Escalation</button>
        <button class="secondary" onclick="setSample('App crashes with HTTP 500 error whenever I upload a CSV file larger than 5MB on Chrome.')">Bug Report</button>
        <button class="secondary" onclick="setSample('You people are total idiots and your garbage service is a scam, shut it down!')">Moderation / Toxicity</button>
        <button class="secondary" onclick="setSample('Hi, how can I reset my API key and enable two-factor authentication?')">General Inquiry</button>
      </div>
    </div>

    <div id="outputCard" class="card hidden">
      <div class="grid">
        <div class="metric"><span>Ticket ID</span><strong id="mTicket">-</strong></div>
        <div class="metric"><span>Intent</span><strong id="mIntent">-</strong></div>
        <div class="metric"><span>Confidence</span><strong id="mConf">-</strong></div>
        <div class="metric"><span>Urgency</span><strong id="mUrgency">-</strong></div>
        <div class="metric"><span>Assigned Queue</span><strong id="mQueue">-</strong></div>
        <div class="metric"><span>Status</span><strong id="mStatus">-</strong></div>
      </div>

      <strong>Action Taken</strong>
      <pre id="mAction"></pre>

      <strong>Extracted Entities</strong>
      <pre id="mEntities"></pre>

      <strong>Generated Response Draft</strong>
      <pre id="mDraft"></pre>

      <strong>Agent Execution Trace</strong>
      <div id="mTraces"></div>
    </div>
  </div>

  <script>
    function setSample(text) {
      document.getElementById("ticketInput").value = text;
    }

    async function runTriage() {
      const text = document.getElementById("ticketInput").value.trim();
      if (!text) return;
      const btn = document.getElementById("runBtn");
      btn.disabled = true;
      btn.textContent = "Processing...";

      try {
        const res = await fetch("/api/triage", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Request failed");

        document.getElementById("outputCard").classList.remove("hidden");
        document.getElementById("mTicket").textContent = data.ticket_id;
        document.getElementById("mIntent").textContent = data.intent;
        document.getElementById("mConf").textContent = (Number(data.confidence) * 100).toFixed(1) + "%";
        document.getElementById("mUrgency").textContent = data.urgency;
        document.getElementById("mQueue").textContent = data.assigned_queue;
        document.getElementById("mStatus").textContent = data.status;
        document.getElementById("mAction").textContent = data.action_taken;
        document.getElementById("mEntities").textContent =
          data.entities && Object.keys(data.entities).length ? JSON.stringify(data.entities, null, 2) : "None detected";
        document.getElementById("mDraft").textContent = data.response_draft;

        const tracesEl = document.getElementById("mTraces");
        tracesEl.innerHTML = "";
        (data.traces || []).forEach(t => {
          const div = document.createElement("div");
          div.className = "trace";
          div.innerHTML = Object.entries(t)
            .map(([k, v]) => `<strong>${k}:</strong> ${typeof v === "object" ? JSON.stringify(v) : v}`)
            .join("  |  ");
          tracesEl.appendChild(div);
        });
      } catch (err) {
        alert(err.message);
      } finally {
        btn.disabled = false;
        btn.textContent = "Run Triage Agent";
      }
    }
  </script>
</body>
</html>
"""


@app.route("/", methods=["GET"])
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/api/triage", methods=["POST"])
def triage():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Input text is required."}), 400
    result = agent.run(text)
    return jsonify(asdict(result))


@app.route("/api/history", methods=["GET"])
def history():
    if not os.path.exists(LOG_PATH):
        return jsonify([])
    with open(LOG_PATH, "r", encoding="utf-8") as f:
        return jsonify(json.load(f))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
