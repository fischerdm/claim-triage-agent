"""Step 1: build a ground-truth spec table, then ask Claude to write realistic
Swiss motor-claim text matching each spec. Labels are an INPUT to generation
(not inferred by the LLM afterwards), so the resulting ground truth is clean.
"""

import random

from langchain_anthropic import ChatAnthropic
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from claim_triage.schemas import ClaimSpec

MODEL = "claude-sonnet-5"

CAR_MODELS = [
    "VW Golf", "Audi A3", "Opel Corsa", "Skoda Octavia", "Renault Clio",
    "Fiat Punto", "Toyota Yaris", "BMW 3er", "Ford Fiesta", "Seat Ibiza",
]
LOCATIONS = [
    "in Zürich", "in Bern", "in Basel", "in Luzern", "in Genf", "in St. Gallen",
    "in Winterthur", "in Lausanne", "auf der Autobahn A1", "in einem Parkhaus beim Bahnhof",
]
WEATHER = ["Regen", "Schnee", "Glatteis", "starkem Wind", "Nebel", "Hagel"]

HINT_TEMPLATES = {
    "tpl": [
        "Beim Rückwärtsausparken {location} touchierte der Melder das Auto einer anderen Person (ein {car}); nur das andere Fahrzeug wurde beschädigt, das eigene Auto blieb unversehrt.",
        "Der Melder ist an einer Kreuzung {location} nicht rechtzeitig gebremst und in den {car} vor ihm gefahren; nur die Stossstange des anderen Autos wurde beschädigt.",
        "Beim Spurwechsel touchierte der Melder einen {car}, der neben ihm fuhr; dessen Kotflügel wurde eingedrückt, am eigenen Auto ist nichts passiert.",
        "Der Melder hat beim Ausparken die Tür geöffnet und einen vorbeifahrenden Velofahrer touchiert, der stürzte und sich leicht verletzte.",
        "An einer Vorfahrtsstrasse {location} hat der Melder einem {car} die Vorfahrt genommen und ist in dessen Seite gefahren; nur das andere Auto wurde beschädigt.",
    ],
    "collision": [
        "Wegen {weather} ist der Melder in einer Kurve {location} ins Schleudern geraten und seitlich in die Leitplanke gekracht; nur das eigene Auto wurde beschädigt.",
        "Der Melder ist {location} beim Einparken rückwärts gegen einen Betonpfosten gefahren; nur das eigene Auto wurde beschädigt.",
        "Auf der Fahrt {location} hat der Melder die Kontrolle verloren und ist frontal in einen Wegweiser gefahren.",
        "Der Melder hat eine Verkehrsinsel übersehen und ist mit dem {car} draufgefahren, die Front ist stark beschädigt.",
    ],
    "partial_casco": [
        "Das {car} des Melders stand über Nacht {location} draussen; am Morgen war die Frontpartie von einem Marderbiss beschädigt (durchgebissene Kabel).",
        "Während eines schweren Unwetters mit {weather} {location} wurden Dach und Motorhaube des {car} vom Hagel getroffen.",
        "Das {car} des Melders wurde letzte Nacht {location} aus der Einfahrt gestohlen.",
        "Bei der Fahrt {location} ist dem Melder ein Reh vor das Auto gelaufen; die Front des {car} ist beschädigt.",
        "Ein Sturm hat {location} einen Ast auf das parkierte {car} des Melders fallen lassen, das Dach ist verbeult.",
    ],
    "glass": [
        "{location} hat ein vorausfahrender Lastwagen einen Stein aufgewirbelt, der einen Sprung in der Windschutzscheibe des Melders verursachte.",
        "Beim Fahren {location} gab es plötzlich einen lauten Knall und die Frontscheibe des {car} hat einen tiefen Riss.",
    ],
    "parking_damage": [
        "Der Melder hat sein {car} morgens {location} abgestellt; als er zurückkam, war ein langer Kratzer an der Seite, aber es gab keinen Zettel oder Hinweis auf den Verursacher.",
        "Das parkierte {car} des Melders {location} wurde angefahren, der Verursacher hat sich nicht gemeldet (Fahrerflucht).",
    ],
    "tpl_collision": [
        "Der Melder ist {location} nicht rechtzeitig gebremst und in den {car} vor ihm gefahren; sowohl die Front des eigenen Autos als auch das Heck des anderen Fahrzeugs wurden beschädigt.",
        "Beim Abbiegen {location} hat der Melder einen entgegenkommenden {car} touchiert; beide Autos haben sichtbare Schäden davongetragen.",
        "{location} ist der Melder bei Glatteis ins Schleudern geraten und seitlich in einen {car} gekracht; das eigene Auto und das andere Fahrzeug wurden beschädigt.",
    ],
}

FEW_SHOT_EXAMPLES = """\
Haftpflicht: "Ich habe beim Rückwärtsausparken den hinter mir stehenden VW Golf touchiert. Meine Stossstange ist okay, aber beim anderen Auto ist die Tür eingedellt."
Kollisionskasko: "Wegen Aquaplaning bin ich in der Kurve ins Schleudern geraten und seitlich in die Leitplanke gekracht. Die gesamte rechte Fahrzeugseite ist zerkratzt."
Teilkasko: "Mein Auto stand gestern Abend während des schweren Unwetters draussen. Das Dach und die Motorhaube weisen nun unzählige Hageldellen auf."
Glas: "Auf der Autobahn hat ein vorausfahrender Lastwagen einen Stein aufgewirbelt. Jetzt habe ich einen tiefen Knacks mit Rissbildung in der Windschutzscheibe."
Parkschaden: "Ich habe mein Auto am Morgen im Parkhaus abgestellt. Als ich zurückkam, war hinten links ein langer Kratzer, aber es gab keinen Zettel."
"""

GENERATION_SYSTEM_PROMPT = """Du generierst Trainingsdaten: realistische Schadenmeldungen von Schweizer \
Autofahrern für eine Kfz-Versicherung. Schreibe in der Ich-Perspektive, in klarem \
Schweizer Hochdeutsch mit gelegentlichen Mundart-Einflüssen (z.B. "isch", "d'Frontscheibe"), \
nicht in Lehrbuch-Deutsch. 2-4 Sätze. Nenne NIE den Namen der Deckung (Haftpflicht, \
Kollisionskasko usw.) explizit - beschreibe nur, was passiert ist, wie ein echter Kunde \
das tun würde.

Referenzbeispiele für Ton und Stil (nicht kopieren):
{examples}"""

HUMAN_PROMPT = """Szenario: {scenario_hint}
{injury_instruction}
{amount_instruction}
Schreibe NUR den Schadentext, keine Erklärung, kein Label."""


def build_specs(seed: int = 42) -> list[ClaimSpec]:
    rng = random.Random(seed)
    counts = {
        "tpl": 36, "collision": 36, "partial_casco": 36,
        "glass": 31, "parking_damage": 31, "tpl_collision": 30,
    }
    amount_ranges = {
        "tpl": (500, 15000), "collision": (800, 20000), "partial_casco": (300, 15000),
        "glass": (200, 1200), "parking_damage": (200, 3000), "tpl_collision": (1000, 25000),
    }
    injury_eligible = {"tpl", "collision", "tpl_collision"}

    specs: list[ClaimSpec] = []
    claim_id = 0
    for category, n in counts.items():
        templates = HINT_TEMPLATES[category]
        for i in range(n):
            template = templates[i % len(templates)]
            hint = template.format(
                car=rng.choice(CAR_MODELS),
                location=rng.choice(LOCATIONS),
                weather=rng.choice(WEATHER),
            )
            hint = hint[0].upper() + hint[1:]
            bodily_injury = category in injury_eligible and rng.random() < 0.15
            has_amount = rng.random() < 0.5
            claim_amount = round(rng.uniform(*amount_ranges[category]), 2) if has_amount else None

            specs.append(ClaimSpec(
                id=claim_id,
                tpl=category in ("tpl", "tpl_collision"),
                collision=category in ("collision", "tpl_collision"),
                partial_casco=category == "partial_casco",
                glass=category == "glass",
                parking_damage=category == "parking_damage",
                bodily_injury=bodily_injury,
                claim_amount=claim_amount,
                scenario_hint=hint,
            ))
            claim_id += 1

    rng.shuffle(specs)
    for i, spec in enumerate(specs):
        spec.id = i
    return specs


def build_generation_chain():
    prompt = ChatPromptTemplate.from_messages([
        ("system", GENERATION_SYSTEM_PROMPT),
        ("human", HUMAN_PROMPT),
    ])
    model = ChatAnthropic(model=MODEL, temperature=0.9, max_tokens=300)
    return prompt | model | StrOutputParser()


def _spec_to_chain_input(spec: ClaimSpec) -> dict:
    injury_instruction = (
        "Erwähne, dass dabei eine Person verletzt wurde."
        if spec.bodily_injury
        else "Erwähne keine Verletzung von Personen."
    )
    amount_instruction = (
        f"Erwähne, dass die Reparatur ungefähr CHF {spec.claim_amount:.0f} kosten wird."
        if spec.claim_amount is not None
        else "Erwähne keinen konkreten Frankenbetrag."
    )
    return {
        "examples": FEW_SHOT_EXAMPLES,
        "scenario_hint": spec.scenario_hint,
        "injury_instruction": injury_instruction,
        "amount_instruction": amount_instruction,
    }


def generate_clean_claims(specs: list[ClaimSpec]) -> list[dict]:
    chain = build_generation_chain()
    inputs = [_spec_to_chain_input(spec) for spec in specs]
    texts = chain.batch(inputs, config={"max_concurrency": 8})

    rows = []
    for spec, text in zip(specs, texts):
        row = spec.model_dump()
        row["text"] = text.strip()
        rows.append(row)
    return rows
