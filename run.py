from __future__ import annotations

import logging
import sys
from pathlib import Path

from src.pipeline import run_pipeline
from src.validator import validate_submission


def main():
    # Set up console logging with clean format
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "data"
    output_dir = base_dir / "output"

    try:
        # Run pipeline
        result = run_pipeline(data_dir=data_dir, output_dir=output_dir)

        # Print clean console report
        print("\n" + "=" * 60)
        print("REDRANK-AI RUN PIPELINE SUMMARY")
        print("=" * 60)
        print(f"Total Candidates:   {result.total_candidates}")
        print(f"Evaluated Valid:    {result.processed_candidates}")
        print(f"Processing Time:    {result.execution_time:.2f} seconds")
        print(f"Output File:        {result.output_path}")

        # Run Validation
        validation = validate_submission(result.output_path)
        if validation.is_valid:
            print("Validation Status:  PASSED")
        else:
            print("Validation Status:  FAILED")
            for err in validation.errors:
                print(f"  - {err}")

        # Top Candidate Details
        if result.ranked_candidates:
            top = result.ranked_candidates[0]
            print("\nTOP CANDIDATE DETAILS")
            print("-" * 30)
            print(f"ID:            {top.candidate.candidate_id}")
            print(f"Name:          {top.candidate.name}")
            print(f"Title:         {top.candidate.current_title}")
            print(f"Experience:    {top.candidate.years_of_experience:.1f} years")
            print(f"Overall Score: {top.score_breakdown.overall_score:.6f}")
            print(f"Skill Score:   {top.score_breakdown.skill_score:.6f}")
            print(f"Signal Score:  {top.score_breakdown.signal_score:.6f}")
            print(f"Integrity:     {top.score_breakdown.integrity_score:.6f}")
        else:
            print("\nNo candidates evaluated.")
        print("=" * 60 + "\n")

    except Exception as exc:
        print(f"\nPipeline run failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
