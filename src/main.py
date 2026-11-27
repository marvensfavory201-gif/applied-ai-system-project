"""
Command line runner for the RAG-Enhanced Music Recommender Simulation.
"""

from src.recommender import load_songs, recommend_songs
from src.rag_retriever import MusicRAGRetriever


def main() -> None:
    songs = load_songs("data/songs.csv")
    retriever = MusicRAGRetriever()

    test_profiles = {
        "1. RAG + Audio Hybrid (Rainy Study)": {
            "query": "reading books in a quiet library on a rainy afternoon",
            "genre": "lofi",
            "energy": 0.35,
        },
        "2. Pure RAG Query (Midnight Highway)": {
            "query": "driving down empty highways at midnight under streetlights",
        },
        "3. Pure RAG Query (Gym Workout)": {
            "query": "lifting weights and high intensity cardio at the gym",
        },
        "4. Audio-Only Profile (Classic Rock)": {
            "genre": "rock",
            "mood": "intense",
            "energy": 0.90,
        },
        "5. Guardrail Test (Off-Topic Query)": {
            "query": "how do I bake a chocolate cake from scratch",
        },
    }

    for profile_name, user_prefs in test_profiles.items():
        print("=" * 70)
        print(f"PROFILE: {profile_name}")
        print(f"Input: {user_prefs}")
        print("=" * 70)

        recommendations = recommend_songs(user_prefs, songs, k=3, retriever=retriever)

        if not recommendations:
            print("🛡️ GUARDRAIL TRIGGERED: Query is unrelated to music or matched no song context.")
            print("   (Logged safely to logs/rag_audit.log)\n")
            continue

        for rank, (song, score, explanation) in enumerate(recommendations, start=1):
            print(f"{rank}. {song['title']} by {song['artist']} (Score: {score:.2f})")
            print(f"   Grounded Reasoning: {explanation}")
        print()


if __name__ == "__main__":
    main()
