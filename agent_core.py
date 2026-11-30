import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Dict, List
from nlp_engine import NLPEngine

KB_SOLUTIONS = {
    "login": "Verify OAuth/session token TTL and clear browser cookies.",
    "database": "Check connection pool limits and restart read-replica service.",
    "webhook": "Inspect endpoint HTTP status and regenerate webhook signing secret.",
    "token": "Refresh JWT signing keys and verify system clock synchronization.",
    "password": "Trigger automated password reset email and verify 2FA recovery codes.",
    "invoice": "Generate PDF billing receipt from billing ledger and dispatch via email.",
}


@dataclass
class AgentTrace:
    step: str
    detail: str


@dataclass
class AgentResult:
    ticket_id: str
    timestamp: str
    input_text: str
    intent: str
    confidence: float
    urgency: str
    entities: Dict[str, List[str]]
    assigned_queue: str
    action_taken: str
    response_draft: str
    status: str
    traces: List[AgentTrace] = field(default_factory=list)


class SupportTriageAgent:
    def __init__(self, log_file: str = "agent_memory.json", confidence_threshold: float = 0.42):
        self.nlp = NLPEngine()
        self.log_file = log_file
        self.confidence_threshold = confidence_threshold

    def _tool_search_kb(self, entities: Dict[str, List[str]]) -> str:
        components = entities.get("COMPONENT", [])
        matches = [f"[{c.upper()}] {KB_SOLUTIONS[c]}" for c in components if c in KB_SOLUTIONS]
        return " | ".join(matches) if matches else "No direct KB match; attached general diagnostic checklist."

    def _tool_log_memory(self, result: AgentResult):
        history = []
        if os.path.exists(self.log_file):
            with open(self.log_file, "r", encoding="utf-8") as f:
                try:
                    history = json.load(f)
                except json.JSONDecodeError:
                    history = []
        history.append(asdict(result))
        with open(self.log_file, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    def run(self, input_text: str) -> AgentResult:
        traces: List[AgentTrace] = []
        ticket_id = f"TKT-{datetime.now().strftime('%H%M%S')}"
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        analysis = self.nlp.analyze(input_text)
        intent = analysis["intent"]
        conf = analysis["confidence"]
        urgency = analysis["urgency"]
        entities = analysis["entities"]
        traces.append(
            AgentTrace(
                "PERCEIVE",
                f"Intent='{intent}' (confidence={conf:.2f}), Urgency='{urgency}', Entities={entities}",
            )
        )

        if len(analysis["cleaned_text"].split()) < 2 or conf < self.confidence_threshold:
            traces.append(
                AgentTrace(
                    "DECIDE",
                    f"Confidence {conf:.2f} below threshold {self.confidence_threshold} or input ambiguous -> Escalating to Human Agent.",
                )
            )
            result = AgentResult(
                ticket_id=ticket_id,
                timestamp=timestamp,
                input_text=input_text,
                intent=intent,
                confidence=conf,
                urgency="REVIEW",
                entities=entities,
                assigned_queue="Tier-2 Human Review",
                action_taken="ESCALATE_LOW_CONFIDENCE",
                response_draft="Your request needs clarification. Please provide error codes, steps to reproduce, or account details.",
                status="ESCALATED",
                traces=traces,
            )
            self._tool_log_memory(result)
            return result

        if intent == "toxicity_abuse":
            queue = "Trust & Safety Moderation"
            action = "QUARANTINE_AND_FLAG_USER"
            draft = "Message flagged by automated policy enforcement and queued for moderator action."
            status = "BLOCKED"
            traces.append(AgentTrace("ACT", "Invoked ModerationTool -> Quarantined message & flagged sender."))

        elif intent == "bug_report":
            kb_note = self._tool_search_kb(entities)
            traces.append(AgentTrace("ACT", f"Invoked KnowledgeBaseTool -> {kb_note}"))
            queue = "Engineering On-Call" if urgency == "CRITICAL" else "Technical Support L1"
            action = "CREATE_JIRA_INCIDENT" if urgency == "CRITICAL" else "AUTO_DIAGNOSE"
            draft = f"Incident logged ({urgency}). Suggested resolution: {kb_note}"
            status = "ACTIONED"

        elif intent == "account_billing":
            kb_note = self._tool_search_kb(entities)
            traces.append(AgentTrace("ACT", f"Invoked BillingLedgerTool & KBTool -> {kb_note}"))
            queue = "Billing & Security Desk"
            action = "PRIORITY_BILLING_TICKET" if urgency == "CRITICAL" else "SELF_SERVICE_GUIDE"
            draft = f"Billing/Account request routed to {queue}. {kb_note}"
            status = "ACTIONED"

        else:
            traces.append(AgentTrace("ACT", "Invoked ProductBacklogTool -> Logged enhancement proposal."))
            queue = "Product Management Backlog"
            action = "LOG_FEATURE_VOTE"
            draft = "Feature request recorded and tagged for upcoming sprint triage."
            status = "LOGGED"

        traces.append(AgentTrace("OBSERVE", f"Assigned to '{queue}' with status='{status}'. Persisting to memory."))
        result = AgentResult(
            ticket_id=ticket_id,
            timestamp=timestamp,
            input_text=input_text,
            intent=intent,
            confidence=conf,
            urgency=urgency,
            entities=entities,
            assigned_queue=queue,
            action_taken=action,
            response_draft=draft,
            status=status,
            traces=traces,
        )
        self._tool_log_memory(result)
        return result