# claim-triage-agent

A small LangChain learning project: generate synthetic Swiss motor-insurance
claim texts, blur them into noisier/more casual versions, then extract
structured fields (coverage labels, bodily injury, claim amount) with an
LLM-based extraction chain.

## Pipeline

1. **Generate** (`src/claim_triage/generate.py`) — build a ground-truth spec
   table (labels are the *input*, not inferred after the fact), then ask
   Claude to write realistic claim text matching each spec.
2. **Blur** (`src/claim_triage/noise.py`) — rewrite each clean text into a
   more casual/dialect-inflected version via a second LangChain chain, then
   inject light keyboard-typo noise.
3. **Extract** (`src/claim_triage/extract.py`) — a structured-output
   extraction chain (`ChatAnthropic.with_structured_output`) turns each noisy
   text back into the coverage/injury/amount fields.
4. **Evaluate** (`src/claim_triage/evaluate.py`) — compares extracted fields
   against the ground truth from step 1 (per-label precision/recall/F1).

## Coverages

`tpl` (Haftpflicht), `collision` (Kollisionskasko), `partial_casco`
(Teilkasko), `glass` (Glas), `parking_damage` (Parkschaden) — represented as
one binary column each, so a single claim can carry multiple labels (e.g. an
at-fault collision where both the reporter's and the other party's cars are
damaged gets `tpl=1, collision=1`). Plus `bodily_injury` (bool) and
`claim_amount` (optional float, only when a concrete CHF amount is stated).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # then set ANTHROPIC_API_KEY
```

## Run

```bash
python scripts/run_pipeline.py
```

Writes `data/raw/clean_claims.csv`, `data/raw/noisy_claims.csv`, and
`data/processed/extracted_claims.csv`, then prints per-label evaluation
metrics.

## LangChain concepts used

- **Structured output** (`with_structured_output` + Pydantic) for reliable,
  validated extraction instead of hand-parsed CSV/JSON.
- **Prompt templates** (`ChatPromptTemplate`) with few-shot style examples.
- **LCEL composition** (`prompt | model | parser`) — the same skeleton is
  reused across generation, blurring, and extraction.
- **`.batch()`** for concurrent calls across the whole dataset.
