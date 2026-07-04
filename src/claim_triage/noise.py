"""Step 2: blur clean claim texts into noisier, more casual/imperfect versions.
An LLM rewrite handles register/dialect drift; a small deterministic pass adds
keyboard-typo noise (LLMs are unreliable at inserting realistic typos on purpose).
"""

import random

from langchain_anthropic import ChatAnthropic
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

MODEL = "claude-sonnet-5"

NOISE_SYSTEM_PROMPT = """Du schreibst Schadentexte informeller und unordentlicher um, so wie \
ein gestresster Kunde sie tatsächlich tippen würde - auf dem Handy, schnell, ohne \
Korrekturlesen. Behalte ALLE Fakten (was passiert ist, Verletzungen, Frankenbeträge) \
exakt bei - ändere nur Stil und Form:
- gelegentlich Grossschreibung am Satzanfang weglassen
- Kommas/Punkte stellenweise weglassen oder falsch setzen
- mehr Mundart-Ausdrücke einstreuen (z.B. "isch", "hends", "chli", "hät")
- kein perfektes Hochdeutsch - so wie echte Kunden schreiben

Gib NUR den umgeschriebenen Text zurück, keine Erklärung."""

_TYPO_ADJACENT = {
    "a": "sq", "b": "vn", "c": "xv", "d": "sf", "e": "wr", "f": "dg",
    "g": "fh", "h": "gj", "i": "uo", "j": "hk", "k": "jl", "l": "k",
    "m": "n", "n": "bm", "o": "ip", "p": "o", "q": "wa", "r": "et",
    "s": "ad", "t": "rz", "u": "yi", "v": "cb", "w": "qe", "x": "zc",
    "y": "tu", "z": "ux",
}


def build_noise_chain():
    prompt = ChatPromptTemplate.from_messages([
        ("system", NOISE_SYSTEM_PROMPT),
        ("human", "{text}"),
    ])
    model = ChatAnthropic(model=MODEL, temperature=0.8, max_tokens=300)
    return prompt | model | StrOutputParser()


def inject_typos(text: str, rate: float = 0.03, seed: int | None = None) -> str:
    rng = random.Random(seed)
    chars = list(text)
    for i, ch in enumerate(chars):
        lower = ch.lower()
        if lower in _TYPO_ADJACENT and rng.random() < rate:
            replacement = rng.choice(_TYPO_ADJACENT[lower])
            chars[i] = replacement.upper() if ch.isupper() else replacement
    return "".join(chars)


def blur_claims(rows: list[dict]) -> list[dict]:
    chain = build_noise_chain()
    inputs = [{"text": row["text"]} for row in rows]
    rewritten = chain.batch(inputs, config={"max_concurrency": 8})

    blurred_rows = []
    for i, (row, text) in enumerate(zip(rows, rewritten)):
        blurred_row = dict(row)
        blurred_row["text"] = inject_typos(text.strip(), seed=row["id"] * 7919 + i)
        blurred_rows.append(blurred_row)
    return blurred_rows
