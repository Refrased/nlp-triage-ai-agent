# Autonomous NLP Support & Moderation AI Agent

**Course:** BTAM531 – Artificial Intelligence (CIA-3)  
**Author:** Ansari Abdullah (USN: 2102408001)  

## Overview
An autonomous Python AI agent that processes unstructured natural language tickets/messages using an NLP pipeline (text normalization, TF-IDF n-gram vectorization, Logistic Regression intent classification, regex Named Entity Recognition, and urgency scoring) and executes a **Perceive → Decide → Act → Observe** agent loop with tool invocation and persistent JSON memory.

## Architecture
- `nlp_engine.py`: Preprocessing, TF-IDF + Logistic Regression intent classifier, NER, urgency assessment.
- `agent_core.py`: Autonomous agent loop, confidence-threshold escalation, Knowledge Base lookup tool, moderation/ticketing actions, persistent memory logging.
- `app.py`: Interactive Streamlit dashboard visualizing agent traces, entity extraction, and memory logs.

## Setup & Execution
```bash
pip install -r requirements.txt
streamlit run app.py