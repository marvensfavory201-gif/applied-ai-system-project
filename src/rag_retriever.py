import json
import os
import re
from datetime import datetime
from typing import Dict, List, Tuple

STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "is", "are", "was", "were", "be", "been", "being",
    "i", "me", "my", "you", "your", "it", "its", "this", "that", "songs",
    "song", "music", "track", "tracks", "playlist", "want", "need", "like", "some"
}


class MusicRAGRetriever:
    """Retrieves relevant song context from a knowledge base with logging and guardrails."""

    def __init__(self, notes_path: str = "data/song_notes.json", log_path: str = "logs/rag_audit.log"):
        self.notes_path = notes_path
        self.log_path = log_path
        self.notes: Dict[int, str] = self._load_notes()
        self.index: Dict[int, set] = self._build_index()

    def _load_notes(self) -> Dict[int, str]:
        """Load song descriptions from JSON and convert string keys to integers."""
        if not os.path.exists(self.notes_path):
            raise FileNotFoundError(f"Knowledge base not found at {self.notes_path}")
        with open(self.notes_path, mode="r", encoding="utf-8") as file:
            raw_data = json.load(file)
        return {int(song_id): text for song_id, text in raw_data.items()}

    def _tokenize(self, text: str) -> set:
        """Clean text, lowercase, and remove common stop words."""
        words = re.findall(r"[a-z0-9]+", text.lower())
        return {w for w in words if w not in STOP_WORDS and len(w) > 2}

    def _build_index(self) -> Dict[int, set]:
        """Pre-tokenize all knowledge base notes for fast retrieval."""
        return {song_id: self._tokenize(text) for song_id, text in self.notes.items()}

    def _log_event(self, query: str, status: str, top_matches: List[Tuple[int, float]]) -> None:
        """Append retrieval metadata and guardrail outcomes to an audit log."""
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_entry = f"[{timestamp}] QUERY='{query}' | STATUS={status} | MATCHES={top_matches}\n"
        with open(self.log_path, mode="a", encoding="utf-8") as log_file:
            log_file.write(log_entry)

    def retrieve(self, query: str) -> Tuple[Dict[int, Tuple[float, str]], bool]:
        """
        Score all songs against a natural language query.
        Returns: (dict of {song_id: (relevance_score, retrieved_note)}, is_valid_query)
        """
        query_tokens = self._tokenize(query)

        # Guardrail 1: Empty or meaningless query
        if not query_tokens:
            self._log_event(query, "BLOCKED_EMPTY_QUERY", [])
            return {}, False

        results: Dict[int, Tuple[float, str]] = {}
        ranked_scores: List[Tuple[int, float]] = []

        for song_id, note_tokens in self.index.items():
            overlap = query_tokens.intersection(note_tokens)
            if overlap:
                # Score scaled up to +3.0 points based on keyword match ratio
                relevance_score = (len(overlap) / len(query_tokens)) * 3.0
                results[song_id] = (relevance_score, self.notes[song_id])
                ranked_scores.append((song_id, round(relevance_score, 2)))

        ranked_scores.sort(key=lambda x: x[1], reverse=True)

        # Guardrail 2: Off-topic query with zero matches in the music knowledge base
        if not results:
            self._log_event(query, "BLOCKED_NO_RELEVANT_MATCHES", [])
            return {}, False

        self._log_event(query, "SUCCESS", ranked_scores[:3])
        return results, True
