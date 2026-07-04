"""Run the full pipeline: generate -> blur -> extract -> evaluate."""

import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from claim_triage.evaluate import evaluate
from claim_triage.extract import extract_claims
from claim_triage.generate import build_specs, generate_clean_claims
from claim_triage.noise import blur_claims

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    load_dotenv()

    print("Building generation spec table...")
    specs = build_specs()

    print(f"Generating {len(specs)} clean claim texts...")
    clean_rows = generate_clean_claims(specs)
    clean_df = pd.DataFrame(clean_rows)
    clean_path = DATA_DIR / "raw" / "clean_claims.csv"
    clean_df.to_csv(clean_path, index=False)
    print(f"Wrote {clean_path}")

    print("Blurring texts (informal rewrite + typo injection)...")
    noisy_rows = blur_claims(clean_rows)
    noisy_df = pd.DataFrame(noisy_rows)
    noisy_path = DATA_DIR / "raw" / "noisy_claims.csv"
    noisy_df.to_csv(noisy_path, index=False)
    print(f"Wrote {noisy_path}")

    print("Extracting structured fields from noisy texts...")
    extracted_rows = extract_claims(noisy_rows)
    extracted_df = pd.DataFrame(extracted_rows)
    extracted_path = DATA_DIR / "processed" / "extracted_claims.csv"
    extracted_df.to_csv(extracted_path, index=False)
    print(f"Wrote {extracted_path}")

    print("\nEvaluating extraction against ground truth...")
    evaluate(clean_df, extracted_df)


if __name__ == "__main__":
    main()
