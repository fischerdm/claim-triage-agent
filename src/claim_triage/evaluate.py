"""Step 4: compare extraction output against the generation ground truth."""

import pandas as pd
from sklearn.metrics import classification_report

LABEL_COLUMNS = ["tpl", "collision", "partial_casco", "glass", "parking_damage", "bodily_injury"]


def evaluate(ground_truth: pd.DataFrame, extracted: pd.DataFrame) -> None:
    merged = ground_truth.merge(extracted, on="id", suffixes=("_true", "_pred"))

    for label in LABEL_COLUMNS:
        y_true = merged[f"{label}_true"]
        y_pred = merged[f"{label}_pred"]
        print(f"\n=== {label} ===")
        print(classification_report(y_true, y_pred, zero_division=0))

    has_amount_true = merged["claim_amount_true"].notna()
    has_amount_pred = merged["claim_amount_pred"].notna()
    presence_match = (has_amount_true == has_amount_pred).mean()
    print(f"\nclaim_amount presence match rate: {presence_match:.1%}")

    both_present = has_amount_true & has_amount_pred
    if both_present.any():
        rel_error = (
            (merged.loc[both_present, "claim_amount_pred"] - merged.loc[both_present, "claim_amount_true"]).abs()
            / merged.loc[both_present, "claim_amount_true"]
        )
        within_10pct = (rel_error <= 0.10).mean()
        print(f"claim_amount within 10% (when both present): {within_10pct:.1%} (n={both_present.sum()})")
