import re
from typing import Dict, List, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

TRAINING_DATA: List[Tuple[str, str]] = [
    ("application crashes with 500 internal server error on login", "bug_report"),
    ("bot is not responding to slash commands after update", "bug_report"),
    ("database connection timeout when fetching user records", "bug_report"),
    ("screen freezes when uploading large csv file", "bug_report"),
    ("authentication token expires immediately after signin", "bug_report"),
    ("webhook fails to post notifications to channel", "bug_report"),
    ("please add dark mode support to the dashboard", "feature_request"),
    ("can we export analytics reports as pdf and excel", "feature_request"),
    ("would love automated daily summary emails", "feature_request"),
    ("add multi-language support for regional users", "feature_request"),
    ("allow custom role permissions for moderators", "feature_request"),
    ("integrate calendar reminders with task deadlines", "feature_request"),
    ("i was charged twice for my monthly subscription", "account_billing"),
    ("how do i reset my password and enable two factor auth", "account_billing"),
    ("need an invoice for last month payment", "account_billing"),
    ("cancel my pro plan and issue a refund", "account_billing"),
    ("my account is locked after too many login attempts", "account_billing"),
    ("update credit card details on my profile", "account_billing"),
    ("you are completely useless and stupid shut down this trash", "toxicity_abuse"),
    ("spam link free crypto click here now win money", "toxicity_abuse"),
    ("i will hack your server and leak user data", "toxicity_abuse"),
    ("worst garbage service ever go to hell idiots", "toxicity_abuse"),
    ("buy followers cheap visit scam site immediately", "toxicity_abuse"),
    ("shut up nobody asked you loser", "toxicity_abuse"),
]

URGENCY_KEYWORDS = {
    "critical": ["hack", "leak", "crash", "500", "locked", "charged twice", "down", "immediately"],
    "high": ["timeout", "fails", "refund", "broken", "error", "not responding"],
}

ENTITY_PATTERNS = {
    "HTTP_CODE": r"\b[45]\d{2}\b",
    "FILE_TYPE": r"\b(?:csv|pdf|excel|json|txt|png)\b",
    "COMPONENT": r"\b(?:login|database|webhook|dashboard|api|token|server|bot|invoice|password)\b",
}


class NLPEngine:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.classifier = LogisticRegression(max_iter=500)
        self._train()

    def preprocess(self, text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text

    def _train(self):
        texts = [self.preprocess(t) for t, _ in TRAINING_DATA]
        labels = [label for _, label in TRAINING_DATA]
        X = self.vectorizer.fit_transform(texts)
        self.classifier.fit(X, labels)

    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        lowered = text.lower()
        found = {}
        for label, pattern in ENTITY_PATTERNS.items():
            matches = sorted(set(re.findall(pattern, lowered)))
            if matches:
                found[label] = matches
        return found

    def assess_urgency(self, text: str, intent: str) -> str:
        lowered = text.lower()
        if intent == "toxicity_abuse" or any(k in lowered for k in URGENCY_KEYWORDS["critical"]):
            return "CRITICAL"
        if any(k in lowered for k in URGENCY_KEYWORDS["high"]):
            return "HIGH"
        return "NORMAL"

    def analyze(self, raw_text: str) -> Dict:
        cleaned = self.preprocess(raw_text)
        vec = self.vectorizer.transform([cleaned])
        probs = self.classifier.predict_proba(vec)[0]
        classes = self.classifier.classes_

        best_idx = int(probs.argmax())
        intent = str(classes[best_idx])
        confidence = float(probs[best_idx])
        entities = self.extract_entities(raw_text)
        urgency = self.assess_urgency(raw_text, intent)

        return {
            "cleaned_text": cleaned,
            "intent": intent,
            "confidence": confidence,
            "all_scores": {str(c): round(float(p), 3) for c, p in zip(classes, probs)},
            "entities": entities,
            "urgency": urgency,
        }