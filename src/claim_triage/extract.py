"""Step 3: extract structured fields from a (noisy) claim text via LangChain
structured output — this is the actual triage/classification logic."""

from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate

from claim_triage.schemas import ExtractedClaim

MODEL = "claude-sonnet-5"

EXTRACTION_SYSTEM_PROMPT = """Du analysierst Schadentexte von Schweizer Autoversicherungen \
und ordnest sie den betroffenen Deckungen zu. Ein Text kann MEHRERE Deckungen gleichzeitig \
betreffen (z.B. wenn der Melder einen Unfall verursacht hat, bei dem sowohl das eigene wie \
auch das gegnerische Auto beschädigt wurde).

Deckungen:
- tpl (Haftpflicht): Schaden am Fahrzeug/Eigentum/einer Person einer DRITTEN Partei.
- collision (Kollisionskasko): Schaden am EIGENEN Fahrzeug des Melders durch einen Unfall \
oder selbstverschuldetes Ereignis (z.B. Schleudern, Anfahren eines Pfostens), auch wenn dabei \
gleichzeitig ein Dritter beschädigt wurde.
- partial_casco (Teilkasko): Marderbiss, Hagel, Sturm, Feuer oder Diebstahl des eigenen Fahrzeugs.
- glass (Glas): Schaden an der Windschutzscheibe/Fenster, typischerweise durch Steinschlag.
- parking_damage (Parkschaden): Schaden an einem parkierten, unbeaufsichtigten Fahrzeug ohne \
bekannten Verursacher (Fahrerflucht).

Setze bodily_injury auf true nur wenn der Text explizit eine verletzte Person erwähnt. \
Extrahiere claim_amount nur wenn ein konkreter Frankenbetrag im Text genannt wird, sonst null."""

EXTRACTION_HUMAN_PROMPT = "Schadentext:\n{text}"


def build_extraction_chain():
    prompt = ChatPromptTemplate.from_messages([
        ("system", EXTRACTION_SYSTEM_PROMPT),
        ("human", EXTRACTION_HUMAN_PROMPT),
    ])
    model = ChatAnthropic(model=MODEL, temperature=0).with_structured_output(ExtractedClaim)
    return prompt | model


def extract_claims(rows: list[dict]) -> list[dict]:
    chain = build_extraction_chain()
    inputs = [{"text": row["text"]} for row in rows]
    results: list[ExtractedClaim] = chain.batch(inputs, config={"max_concurrency": 8})

    extracted_rows = []
    for row, result in zip(rows, results):
        extracted_row = {"id": row["id"], "text": row["text"], **result.model_dump()}
        extracted_rows.append(extracted_row)
    return extracted_rows
