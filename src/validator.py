from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ValidationResult:
    """
    Result of the submission verification checks.
    """
    is_valid: bool
    errors: list[str]


def validate_submission(path: str | Path) -> ValidationResult:
    """
    Validate a submission CSV against all challenge criteria.

    Checks:
      1. File existence
      2. Headers exactly match ['candidate_id', 'rank', 'score', 'reasoning']
      3. Exactly 100 rows (excluding header)
      4. Unique candidate_ids
      5. Ranks start at 1, are continuous, and sorted ascending (row 1=1, row 2=2...)
      6. Scores are valid floats in [0.0, 1.0]
      7. Reasoning is non-empty and strictly <= 120 characters

    Parameters
    ----------
    path : str | Path
        Path to the submission CSV to validate.

    Returns
    -------
    ValidationResult
    """
    p = Path(path)
    errors: list[str] = []

    if not p.is_file():
        return ValidationResult(
            is_valid=False,
            errors=[f"Submission file does not exist: {p}"],
        )

    try:
        with p.open("r", newline="", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            try:
                header = next(reader)
            except StopIteration:
                return ValidationResult(
                    is_valid=False,
                    errors=["Submission file is empty."],
                )

            expected_header = ["candidate_id", "rank", "score", "reasoning"]
            if header != expected_header:
                errors.append(
                    f"Invalid headers. Expected {expected_header}, got {header}"
                )

            rows = list(reader)
    except Exception as exc:
        return ValidationResult(
            is_valid=False,
            errors=[f"Failed to read submission CSV: {exc}"],
        )

    if len(rows) != 100:
        errors.append(f"Expected exactly 100 candidate rows, got {len(rows)}")

    candidate_ids: set[str] = set()
    ranks: list[int] = []

    for idx, row in enumerate(rows, start=1):
        if len(row) != 4:
            errors.append(f"Row {idx} does not have exactly 4 columns: {row}")
            continue

        cid, r_str, s_str, reason = row

        # Unique candidate_id
        if cid in candidate_ids:
            errors.append(f"Row {idx}: Duplicate candidate_id found: '{cid}'")
        candidate_ids.add(cid)

        # Rank format
        try:
            rank = int(r_str)
            ranks.append(rank)
        except ValueError:
            errors.append(f"Row {idx}: Rank '{r_str}' is not an integer.")

        # Score format & bounds
        try:
            score = float(s_str)
            if not (0.0 <= score <= 1.0):
                errors.append(
                    f"Row {idx}: Score {score} is out of bounds [0.0, 1.0]."
                )
        except ValueError:
            errors.append(f"Row {idx}: Score '{s_str}' is not a valid float.")

        # Reasoning length
        stripped_reason = reason.strip()
        if not stripped_reason:
            errors.append(f"Row {idx}: Reasoning is empty or whitespace only.")
        elif len(reason) > 120:
            errors.append(
                f"Row {idx}: Reasoning length {len(reason)} exceeds 120 characters limit."
            )

    # Rank continuity and order
    if ranks:
        if ranks[0] != 1:
            errors.append(f"Ranks do not start at 1. First row rank is {ranks[0]}.")

        # Verify ordering and continuity: row i must have rank i
        for idx, rank in enumerate(ranks, start=1):
            if rank != idx:
                errors.append(
                    f"Order mismatch: Row {idx} has rank {rank}, expected {idx}."
                )

    return ValidationResult(is_valid=len(errors) == 0, errors=errors)
