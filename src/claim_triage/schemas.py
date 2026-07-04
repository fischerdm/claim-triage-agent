"""Pydantic schemas shared across the generation and extraction chains.

`CoverageFields` is the single source of truth for the table columns so that
ground truth (`ClaimSpec`) and model output (`ExtractedClaim`) are directly
comparable field-by-field in `evaluate.py`.
"""

from typing import Optional

from pydantic import BaseModel, Field


class CoverageFields(BaseModel):
    tpl: bool = Field(description="Haftpflicht: damage caused to a THIRD PARTY's vehicle/property/person.")
    collision: bool = Field(
        description="Kollisionskasko: damage to the REPORTER's OWN vehicle from a collision or self-inflicted accident (e.g. skidding into a guardrail, rear-ending someone while at fault)."
    )
    partial_casco: bool = Field(
        description="Teilkasko: damage from marten/animal bite, hail, storm, flood, fire, or theft of the reporter's own vehicle."
    )
    glass: bool = Field(description="Glas: windshield or window glass damage, typically from a stone chip on the road.")
    parking_damage: bool = Field(
        description="Parkschaden: damage found on a parked, unattended vehicle with no identified other party (hit-and-run)."
    )
    bodily_injury: bool = Field(description="Whether the text mentions any person being injured.")
    claim_amount: Optional[float] = Field(
        default=None, description="Claim amount in CHF if a concrete number is stated in the text, else null."
    )


class ClaimSpec(CoverageFields):
    """Ground-truth generation spec: one row = the labels a generated text must match."""

    id: int
    scenario_hint: str = Field(description="Short instruction describing the scenario to write about.")


class ExtractedClaim(CoverageFields):
    """Output of the extraction chain for a single claim text."""
