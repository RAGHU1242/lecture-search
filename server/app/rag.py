"""Step 5 of the RAG pipeline: answer ONLY from the retrieved chunks, with citations."""
import re

from .timeutil import format_time

NOT_COVERED = "This lecture doesn't seem to cover that. Try rephrasing, or ask about something discussed in the video."

PROMPT = """You are a teaching assistant answering questions about ONE lecture video.
Use ONLY the numbered transcript excerpts below. Each has its time in the video.

Rules:
- Answer in 2-5 clear sentences, simply, like explaining to a student.
- After each fact, cite the excerpt it came from, like [S1] or [S2][S3].
- If the excerpts do not contain the answer, reply exactly: NOT_COVERED
- Do not use outside knowledge. Do not invent timestamps.
- Answer in the same language as the question.

Lecture: {title}

Excerpts:
{excerpts}

Question: {question}
Answer:"""


def build_prompt(title: str, question: str, sources: list[dict]) -> str:
    excerpts = "\n\n".join(
        f"[S{n}] ({format_time(s['start'])} - {format_time(s['end'])})\n{s['text']}"
        for n, s in enumerate(sources, start=1)
    )
    return PROMPT.format(title=title, excerpts=excerpts, question=question)


def cited_numbers(answer: str, n_sources: int) -> list[int]:
    """'... [S2] ... [S1][S2] ... [S9]' with 3 sources -> [1, 2] (ignores made-up S9)."""
    nums = {int(n) for n in re.findall(r"\[S(\d+)\]", answer)}
    return sorted(n for n in nums if 1 <= n <= n_sources)


def answer_question(provider, title: str, question: str, hits: list[dict]) -> dict:
    sources = [
        {"start": h["start"], "end": h["end"], "text": h["text"], "score": round(h["score"], 3)}
        for h in hits
    ]

    # Guardrail 1: if even the best chunk is a weak match, don't ask the LLM at all.
    if not sources or sources[0]["score"] < provider.min_score:
        return {"answer": NOT_COVERED, "covered": False, "sources": [], "cited": []}

    text = provider.generate(build_prompt(title, question, sources))

    # Guardrail 2: the model itself says the excerpts don't answer it.
    if not text or "NOT_COVERED" in text:
        return {"answer": NOT_COVERED, "covered": False, "sources": sources, "cited": []}

    return {"answer": text, "covered": True, "sources": sources, "cited": cited_numbers(text, len(sources))}
