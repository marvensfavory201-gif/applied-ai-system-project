# Model Card: Hybrid Audio & RAG Music Recommender

## 1. System Overview & Intended Use
This system recommends songs from a curated catalog (`data/songs.csv`) by blending quantitative audio features (`genre`, `mood`, `energy`, `valence`, `acousticness`) with natural language scenario retrieval (`data/song_notes.json`). It is intended for personal playlist discovery and educational demonstration of Retrieval-Augmented Generation (RAG) with deterministic guardrails.

---

## 2. Limitations and Biases
* **Small, Static Catalog Bias:** The knowledge base currently contains only 18 songs across mainstream genres. Because recommendations are strictly bounded by this dataset, niche cultures, non-English music, and emerging artists are underrepresented.
* **Exact Keyword Matching Limitations:** The pure-Python retriever relies on stop-word-filtered keyword overlap rather than semantic vector embeddings. If a user types synonyms that do not appear in `song_notes.json` (e.g., *"working out"* instead of *"lifting weights"* or *"cardio"*), relevant tracks may receive a lower score or fail to retrieve.
* **Subjective Mood & Context Labels:** Mood tags and song descriptions reflect a single author's interpretation of how a track feels. A song labeled `"chill"` or `"nostalgic"` for one listener might feel `"sad"` or `"distracting"` to another.

---

## 3. Potential Misuse and Prevention Guardrails
* **Potential Misuse:**
  * **Prompt Injection & Off-Topic Abuse:** Users could input unrelated instructions, harmful prompts, or spam queries to manipulate the recommendation explanations or pollute system logs.
  * **Emotional Harm During Vulnerable States:** If a user enters a query expressing severe distress or self-harm, blindly recommending melancholic or aggressive tracks could worsen their emotional state.
* **Prevention Strategies:**
  * **Relevance & Stop-Word Guardrails (`src/rag_retriever.py`):** Queries that contain only filler words or have zero overlap with the music knowledge base are immediately blocked (`BLOCKED_EMPTY_QUERY` / `BLOCKED_NO_RELEVANT_MATCHES`) instead of returning forced or hallucinated outputs.
  * **Audit Logging (`logs/rag_audit.log`):** Every query and guardrail decision is timestamped and logged so developers can audit unusual input patterns and add crisis-keyword safety blocks in future production versions.

---

## 4. Surprises During Reliability Testing
* **Filler-Word False Positives:** While testing off-topic queries, I was surprised to discover that prompts like *"I want some music for baking a cake"* initially bypassed the off-topic guardrail. Because generic words like `"music"` or `"songs"` appeared in the song descriptions, the retriever awarded partial relevance scores to unrelated queries. Adding a domain-specific stop-word list (`"music"`, `"songs"`, `"track"`, `"playlist"`) immediately fixed this vulnerability.

---

## 5. Collaboration with AI
* **Suggestion Accepted:** I accepted the AI's architectural recommendation to separate the text retrieval engine (`src/rag_retriever.py`) from the audio scoring engine (`src/recommender.py`) and to add timestamped audit logging (`logs/rag_audit.log`). Keeping retrieval modular made it easy to write isolated `pytest` unit tests for both the guardrails and the hybrid ranker.
* **Suggestion Rejected / Changed:** Early in the design phase, I considered using an external LLM API and a heavy vector database to generate song explanations. I rejected that approach because requiring paid API keys and external cloud services was over-engineered for an 18-song catalog and would break offline reproducibility. Instead, I implemented a transparent, deterministic pure-Python keyword retriever that runs reliably in any environment with zero external dependencies.
