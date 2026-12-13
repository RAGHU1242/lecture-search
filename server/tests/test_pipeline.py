"""Unit tests for the RAG pipeline. No database, no API key, no internet."""
import pytest
from app.chunking import build_chunks, clean
from app.providers import FakeProvider
from app.rag import NOT_COVERED, answer_question, build_prompt, cited_numbers
from app.retrieval import numpy_search
from app.timeutil import format_time
from app.transcript import extract_video_id


def seg(start, text, duration=5):
    return {"start": start, "duration": duration, "text": text}


# ---------- transcript helpers ----------

def test_extract_video_id_from_many_link_shapes():
    vid = "dQw4w9WgXcQ"
    for url in [
        f"https://www.youtube.com/watch?v={vid}",
        f"https://youtube.com/watch?v={vid}&t=42s",
        f"https://youtu.be/{vid}?si=abc",
        f"https://www.youtube.com/shorts/{vid}",
        f"https://www.youtube.com/embed/{vid}",
        vid,
    ]:
        assert extract_video_id(url) == vid
    assert extract_video_id("https://example.com/video") is None


def test_format_time():
    assert format_time(5) == "0:05"
    assert format_time(125) == "2:05"
    assert format_time(3725) == "1:02:05"


# ---------- chunking ----------

def test_clean_removes_caption_noise():
    assert clean("[Music] hello\nworld  [Applause]") == "hello world"


def test_chunks_follow_time_windows_with_overlap():
    segments = [seg(t, f"word{t}") for t in range(0, 150, 5)]  # 150 s of speech
    chunks = build_chunks(segments, window=60, overlap=15)
    # windows start at 0, 45, 90, 135
    assert [c["start"] for c in chunks] == [0, 45, 90, 135]
    # overlap: the second chunk repeats speech from 45-60 s
    assert "word45" in chunks[0]["text"] and "word45" in chunks[1]["text"]
    # every chunk knows where it is in the video
    assert all(c["end"] > c["start"] for c in chunks)


def test_no_speech_means_no_chunks():
    assert build_chunks([]) == []
    assert build_chunks([seg(0, "[Music]")]) == []


# ---------- retrieval ----------

def test_numpy_search_ranks_the_relevant_chunk_first():
    p = FakeProvider()
    texts = [
        "Today we start with the course introduction and grading policy",
        "Normalization removes redundancy: first normal form needs atomic values",
        "A binary search tree keeps smaller keys on the left subtree",
    ]
    chunks = [{"start": i * 60, "end": i * 60 + 60, "text": t, "embedding": v}
              for i, (t, v) in enumerate(zip(texts, p.embed_documents(texts)))]
    hits = numpy_search(p.embed_query("what is first normal form?"), chunks, k=2)
    assert hits[0]["start"] == 60
    assert hits[0]["score"] > hits[1]["score"]


# ---------- answering ----------

def test_citations_ignore_made_up_sources():
    assert cited_numbers("A [S2]. B [S1][S2]. C [S9].", 3) == [1, 2]


def test_prompt_contains_numbered_timed_excerpts():
    prompt = build_prompt("DBMS", "What is 1NF?", [{"start": 65, "end": 125, "text": "atomic values"}])
    assert "[S1] (1:05 - 2:05)" in prompt and "atomic values" in prompt


def test_weak_match_is_refused_without_calling_the_llm():
    class Spy(FakeProvider):
        called = False

        def generate(self, prompt):
            Spy.called = True
            return "should not happen"

    hits = [{"start": 0, "end": 60, "text": "intro", "score": 0.01}]
    result = answer_question(Spy(), "DBMS", "Who won the cricket match?", hits)
    assert result["answer"] == NOT_COVERED and result["covered"] is False
    assert Spy.called is False


def test_model_saying_not_covered_is_respected():
    class NotCovered(FakeProvider):
        def generate(self, prompt):
            return "NOT_COVERED"

    hits = [{"start": 0, "end": 60, "text": "normal form", "score": 0.9}]
    assert answer_question(NotCovered(), "DBMS", "q?", hits)["covered"] is False


def test_good_answer_keeps_sources_and_citations():
    hits = [{"start": 60, "end": 120, "text": "first normal form needs atomic values", "score": 0.9}]
    result = answer_question(FakeProvider(), "DBMS", "what is 1NF", hits)
    assert result["covered"] is True
    assert result["cited"] == [1]
    assert result["sources"][0]["start"] == 60


def test_clip_ranges_cover_the_whole_video():
    from app.providers import clip_ranges

    assert clip_ranges(45) == [(0, 45)]
    ranges = clip_ranges(2739)
    assert len(ranges) == 12 and ranges[0][0] == 0 and ranges[-1][1] == 2739
    assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))  # no gaps, no overlaps


def test_ai_transcript_gets_times_from_its_clip():
    from app.providers import spread_over_clip

    got = spread_over_clip("Good morning everyone here. Today we start.\nAn algorithm is.", 240, 340)
    assert [(s["start"], s["text"]) for s in got] == [
        (240, "Good morning everyone here."), (280, "Today we start."), (310, "An algorithm is."),
    ]


def test_ai_transcript_silent_clip_and_mixed_up_reply():
    from app.providers import spread_over_clip

    assert spread_over_clip("NO_SPEECH", 0, 60) == []
    with pytest.raises(RuntimeError):  # 600 words in 60 seconds
        spread_over_clip("word " * 600, 0, 60)
