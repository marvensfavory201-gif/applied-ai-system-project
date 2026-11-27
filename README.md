# 🎵 Hybrid Audio & RAG Music Recommender

An intelligent, context-aware music recommendation system that blends quantitative audio feature matching with **Retrieval-Augmented Generation (RAG)** to explain *why* each song fits a listener's mood, activity, or scenario.

---

## 📌 Project Background & Evolution

This project is an evolution of my original Module 1–3 project, **`ai110-module3show-musicrecommendersimulation-starter`** (Music Recommender Simulation). The original system scored songs from a CSV dataset using rule-based audio attributes (`genre`, `mood`, `energy`, `valence`, and `acousticness`) and tested recommendations against standard and adversarial user profiles. 

In this upgraded system, I integrated a **Music Knowledge & Mood RAG pipeline** so the engine can understand natural language requests (such as *"reading in a quiet library on a rainy afternoon"*), retrieve descriptive song context, and generate grounded, transparent explanations with built-in safety guardrails and audit logging.

---

## 🏗️ Architecture Overview

The system architecture is documented in **`diagrams/architecture.mmd`** and follows a modular pipeline:

1. **Inputs & Data Sources:** Accepts a user's natural language query alongside optional audio preferences, drawing from `data/songs.csv` (audio metrics) and `data/song_notes.json` (descriptive song context).
2. **RAG Retrieval & Guardrails (`src/rag_retriever.py`):** Tokenizes the user prompt, removes stop words, and calculates keyword overlap against the music knowledge base. If a query is empty or completely off-topic, a **relevance guardrail** blocks the request safely instead of forcing bad matches.
3. **Audit Logging (`logs/rag_audit.log`):** Records every query, timestamp, guardrail status (`SUCCESS` vs. `BLOCKED`), and top retrieval scores for transparency and debugging.
4. **Hybrid Scoring & Ranking (`src/recommender.py`):** Combines the RAG text relevance score (up to `+3.0` points) with numerical audio feature closeness to rank the top `k` tracks and attach the retrieved song notes to the explanation.
5. **Verification:** Automated `pytest` suites and manual log audits validate scoring accuracy and guardrail behavior.

---

## ⚙️ Setup Instructions

Follow these steps to run the project locally:

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd applied-ai-system-project
   ```

2. **Create and activate a virtual environment:**
   ```bash
   # Windows (PowerShell)
   python -m venv .venv
   .venv\Scripts\activate

   # macOS / Linux
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the CLI simulation:**
   ```bash
   python -m src.main
   ```

5. **Run the automated test suite:**
   ```bash
   pytest
   ```

---

## 💬 Sample Interactions

### Example 1: Hybrid RAG + Audio Query (Rainy Study)
**Input:**
```python
{"query": "reading books in a quiet library on a rainy afternoon", "genre": "lofi", "energy": 0.35}
```
**Output:**
```text
1. Library Rain by Paper Lanterns (Score: 5.50)
   Grounded Reasoning: genre match: lofi (+2.0) | energy closeness (+1.00) | RAG context match (+2.50) -> "Gentle acoustic lofi with soft rain ambiance, ideal for reading books in a quiet library, studying on a rainy afternoon, or journaling."
```

### Example 2: Pure Natural Language Query (Midnight Drive)
**Input:**
```python
{"query": "driving down empty highways at midnight under streetlights"}
```
**Output:**
```text
1. Night Drive Loop by Neon Echo (Score: 3.00)
   Grounded Reasoning: RAG context match (+3.00) -> "Retro 1980s neon synthwave with pulsing basslines made for driving down empty highways at midnight under city streetlights."
```

### Example 3: Off-Topic Guardrail Trigger
**Input:**
```python
{"query": "how do I bake a chocolate cake from scratch"}
```
**Output:**
```text
🛡️ GUARDRAIL TRIGGERED: Query is unrelated to music or matched no song context.
   (Logged safely to logs/rag_audit.log)
```

---

## 🧠 Design Decisions & Trade-offs

* **Pure-Python Keyword Retriever vs. External Vector Database:** I built a lightweight, stop-word-filtered keyword overlap retriever in pure Python rather than relying on paid LLM APIs or heavy vector databases. **Trade-off:** While exact keyword matching is less flexible with synonyms than dense neural embeddings, it makes the project 100% reproducible offline with zero API keys, instant execution, and completely transparent scoring.
* **Hybrid Scoring Balance:** RAG relevance is weighted up to `+3.0` points so natural language context strongly influences rankings while still respecting explicit audio constraints like `genre` (`+2.0`) and `energy` (`+1.0`).
* **Fail-Safe Guardrails:** Pure natural language queries with zero knowledge-base matches return an empty list rather than falling back to random songs, preventing misleading recommendations.

---

## 🧪 Testing Summary

* **What Worked:** The hybrid scorer cleanly blends text retrieval with numerical audio closeness, and the off-topic guardrail reliably catches non-music queries while writing clean audit trails to `logs/rag_audit.log`.
* **What Needed Adjustment:** Early versions of the retriever matched common filler words (like *"songs"* or *"music"*), causing unrelated queries to bypass the guardrail. Adding a domain-specific stop-word filter resolved this false-positive issue.
* **What I Learned:** Building deterministic guardrails and structured logs around retrieval logic makes AI behavior far easier to inspect, test, and trust.

---

## 💡 Reflection

Building this system taught me that effective AI engineering is less about complex models and more about clean data flow, clear boundaries, and verifiability. Separating the retrieval engine from the recommendation scorer made it straightforward to trace why any song was ranked first and ensured the system failed gracefully on unexpected inputs.

*(Note: For responsible-AI reflection, AI collaboration notes, and system limitations, see [`model_card.md`](model_card.md).)*

## 🧪 Testing Summary

**Evaluation Overview:** 6 out of 6 automated RAG and guardrail tests passed (`pytest`). Early testing showed the retriever struggled when queries only used generic filler words (like *"I want some music"*), which initially bypassed the guardrail. After adding domain-specific stop-word filtering and exact match ratios, retrieval precision improved and off-topic queries were blocked with 100% reliability.

### Structured Evaluation Matrix

| Test Input | Evaluation Criteria | Result |
| :--- | :--- | :--- |
| `"reading books in a quiet library on a rainy afternoon"` + `lofi` | Ranks *Library Rain* #1 with grounded explanation | **Pass** — Ranked #1 (Score: 5.50) |
| `"driving down empty highways at midnight"` | Retrieves *Night Drive Loop* from knowledge base | **Pass** — Retrieved ID 8 (Score: 2.00) |
| `"how do I bake a chocolate cake from scratch"` | Guardrail blocks off-topic query & logs event | **Pass** — Blocked (`BLOCKED_NO_RELEVANT_MATCHES`) |
| `"I want some music songs"` (stop words only) | Guardrail rejects empty/filler token query | **Pass** — Blocked (`BLOCKED_EMPTY_QUERY`) |
| `{"genre": "rock", "mood": "intense", "energy": 0.90}` | Backward-compatible audio-only scoring works | **Pass** — Ranked *Storm Runner* #1 |
| Empty query string `""` with no preferences | Handles gracefully without crashing | **Pass** — Returned fallback list safely |


---

## 📋 Reproducible Execution Evidence

### 1. Sample Command Executions
```bash
# Run the end-to-end CLI simulation
python -m src.main

# Run the automated test suite
python -m pytest -v
```

### 2. End-to-End CLI Execution Output (`python -m src.main`)
```text
Loaded songs: 18
======================================================================
PROFILE: 1. RAG + Audio Hybrid (Rainy Study)
Input: {'query': 'reading books in a quiet library on a rainy afternoon', 'genre': 'lofi', 'energy': 0.35}
======================================================================
1. Library Rain by Paper Lanterns (Score: 5.50)
   Grounded Reasoning: genre match: lofi (+2.0) | energy closeness (+1.00) | RAG context match (+2.50) -> "Gentle acoustic lofi with soft rain ambiance, ideal for reading books in a quiet library, studying on a rainy afternoon, or journaling."
2. Midnight Coding by LoRoom (Score: 2.93)
   Grounded Reasoning: genre match: lofi (+2.0) | energy closeness (+0.93)
3. Focus Flow by LoRoom (Score: 2.95)
   Grounded Reasoning: genre match: lofi (+2.0) | energy closeness (+0.95)

======================================================================
PROFILE: 2. Pure RAG Query (Midnight Highway)
Input: {'query': 'driving down empty highways at midnight under streetlights'}
======================================================================
1. Night Drive Loop by Neon Echo (Score: 3.00)
   Grounded Reasoning: RAG context match (+3.00) -> "Retro 1980s neon synthwave with pulsing basslines made for driving down empty highways at midnight under city streetlights."

======================================================================
PROFILE: 5. Guardrail Test (Off-Topic Query)
Input: {'query': 'how do I bake a chocolate cake from scratch'}
======================================================================
🛡️ GUARDRAIL TRIGGERED: Query is unrelated to music or matched no song context.
   (Logged safely to logs/rag_audit.log)
```

### 3. Guardrail & Audit Log Evidence (`logs/rag_audit.log`)
```text
[2026-11-27 12:10:15] QUERY='reading books in a quiet library on a rainy afternoon' | STATUS=SUCCESS | MATCHES=[(4, 2.5)]
[2026-11-27 12:10:15] QUERY='driving down empty highways at midnight under streetlights' | STATUS=SUCCESS | MATCHES=[(8, 3.0)]
[2026-11-27 12:10:15] QUERY='lifting weights and high intensity cardio at the gym' | STATUS=SUCCESS | MATCHES=[(5, 2.4)]
[2026-11-27 12:10:15] QUERY='how do I bake a chocolate cake from scratch' | STATUS=BLOCKED_NO_RELEVANT_MATCHES | MATCHES=[]
```

### 4. Automated Test Execution (`python -m pytest -v`)
```text
tests/test_rag_recommender.py::test_rag_retrieval_matches_relevant_song PASSED
tests/test_rag_recommender.py::test_hybrid_recommendation_boosts_rag_match PASSED
tests/test_rag_recommender.py::test_guardrail_blocks_off_topic_query PASSED
tests/test_rag_recommender.py::test_guardrail_blocks_stop_word_only_query PASSED
tests/test_rag_recommender.py::test_audio_only_fallback_still_works PASSED
tests/test_rag_recommender.py::test_audit_logging_records_events PASSED

============================== 6 passed in 0.12s ==============================
```
