import os
import pytest
from src.recommender import load_songs, recommend_songs
from src.rag_retriever import MusicRAGRetriever


@pytest.fixture
def sample_songs():
    """Load the project song dataset for testing."""
    return load_songs("data/songs.csv")


@pytest.fixture
def temp_retriever(tmp_path):
    """Create a MusicRAGRetriever that writes logs to a temporary test file."""
    test_log = tmp_path / "test_rag_audit.log"
    return MusicRAGRetriever(notes_path="data/song_notes.json", log_path=str(test_log))


def test_rag_retrieval_matches_relevant_song(temp_retriever):
    """Verify that a specific scenario query retrieves the expected song ID."""
    results, is_valid = temp_retriever.retrieve("driving down empty highways at midnight")
    assert is_valid is True
    # Song ID 8 is 'Night Drive Loop'
    assert 8 in results
    score, note = results[8]
    assert score > 1.5
    assert "highways" in note.lower()


def test_hybrid_recommendation_boosts_rag_match(sample_songs, temp_retriever):
    """Verify that RAG context boosts the matching lofi track to rank #1."""
    prefs = {
        "query": "reading books in a quiet library on a rainy afternoon",
        "genre": "lofi",
        "energy": 0.35,
    }
    recs = recommend_songs(prefs, sample_songs, k=3, retriever=temp_retriever)
    assert len(recs) == 3
    top_song, top_score, explanation = recs[0]
    assert top_song["title"] == "Library Rain"
    assert top_score > 4.5
    assert "RAG context match" in explanation


def test_guardrail_blocks_off_topic_query(sample_songs, temp_retriever):
    """Verify that completely unrelated queries are safely blocked."""
    prefs = {"query": "how do I bake a chocolate cake from scratch"}
    recs = recommend_songs(prefs, sample_songs, k=3, retriever=temp_retriever)
    assert recs == []


def test_guardrail_blocks_stop_word_only_query(temp_retriever):
    """Verify that queries containing only filler words are safely blocked."""
    results, is_valid = temp_retriever.retrieve("I want some music songs")
    assert is_valid is False
    assert results == {}


def test_audio_only_fallback_still_works(sample_songs, temp_retriever):
    """Verify backward compatibility when no natural language query is provided."""
    prefs = {"genre": "rock", "mood": "intense", "energy": 0.90}
    recs = recommend_songs(prefs, sample_songs, k=2, retriever=temp_retriever)
    assert len(recs) == 2
    assert recs[0][0]["title"] == "Storm Runner"


def test_audit_logging_records_events(temp_retriever):
    """Verify that queries and guardrail decisions are written to the audit log."""
    temp_retriever.retrieve("lifting weights at the gym")
    temp_retriever.retrieve("unrelated plumbing repair question")

    assert os.path.exists(temp_retriever.log_path)
    with open(temp_retriever.log_path, "r", encoding="utf-8") as f:
        log_contents = f.read()

    assert "STATUS=SUCCESS" in log_contents
    assert "STATUS=BLOCKED_NO_RELEVANT_MATCHES" in log_contents
