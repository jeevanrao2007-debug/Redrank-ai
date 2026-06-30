from __future__ import annotations

import csv
from pathlib import Path

from src.ranking_engine import RankedCandidate
from src.reasoning_engine import generate_submission_reason


def write_submission(
    ranked_candidates: list[RankedCandidate],
    output_path: str | Path,
) -> None:
    """
    Write ranked candidates to a CSV file matching the exact submission specification.

    Exactly 100 rows, ranks starting at 1, score rounded to 3 decimal places,
    reasoning <= 120 characters, UTF-8 encoding.

    Parameters
    ----------
    ranked_candidates : list[RankedCandidate]
        List of exactly 100 ranked candidates.
    output_path : str | Path
        Path to write the submission.csv.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        # Header row
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])

        for rc in ranked_candidates:
            reasoning = generate_submission_reason(rc)
            # Formatted to exactly 3 decimal places
            formatted_score = f"{round(rc.score_breakdown.overall_score, 3):.3f}"

            writer.writerow([
                rc.candidate.candidate_id,
                rc.rank,
                formatted_score,
                reasoning,
            ])
