from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Iterable, Optional

from src.models import Candidate, JobRequirements
from src.feature_engineering import FeatureVector, build_feature_vector
from src.signal_engine import SignalMetrics, build_signal_metrics
from src.integrity_checker import IntegrityReport, build_integrity_report
from src.scoring_engine import ScoreBreakdown, calculate_overall_score

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RankedCandidate:
    """
    Represents a candidate after going through the full evaluation and ranking pipeline.

    Attributes
    ----------
    candidate : Candidate
        The raw candidate data model.
    feature_vector : FeatureVector
        The engineered features.
    signal_metrics : SignalMetrics
        The normalized behavioral signal metrics.
    integrity_report : IntegrityReport
        The integrity assessment of the candidate profile.
    score_breakdown : ScoreBreakdown
        Deterministic score breakdown.
    rank : Optional[int]
        The ordinal rank (1-based) of the candidate. None prior to ranking.
    """
    candidate: Candidate
    feature_vector: FeatureVector
    signal_metrics: SignalMetrics
    integrity_report: IntegrityReport
    score_breakdown: ScoreBreakdown
    rank: Optional[int] = None


def evaluate_candidate(
    candidate: Candidate,
    job_req: JobRequirements,
) -> RankedCandidate:
    """
    Orchestrate the full candidate evaluation pipeline for a single Candidate.

    Parameters
    ----------
    candidate : Candidate
    job_req : JobRequirements

    Returns
    -------
    RankedCandidate
    """
    try:
        fv = build_feature_vector(candidate, job_req)
        signals = build_signal_metrics(candidate)
        report = build_integrity_report(candidate)
        breakdown = calculate_overall_score(fv, signals, report)

        return RankedCandidate(
            candidate=candidate,
            feature_vector=fv,
            signal_metrics=signals,
            integrity_report=report,
            score_breakdown=breakdown,
            rank=None,
        )
    except Exception as exc:
        logger.exception(
            "Unexpected failure evaluating candidate %s: %s",
            candidate.candidate_id,
            exc,
        )
        raise


def evaluate_candidates(
    candidates: Iterable[Candidate],
    job_req: JobRequirements,
) -> list[RankedCandidate]:
    """
    Evaluate multiple candidates against job requirements.

    Parameters
    ----------
    candidates : Iterable[Candidate]
    job_req : JobRequirements

    Returns
    -------
    list[RankedCandidate]
    """
    return [evaluate_candidate(c, job_req) for c in candidates]


def rank_candidates(
    ranked_candidates: list[RankedCandidate],
) -> list[RankedCandidate]:
    """
    Sort evaluated candidates using stable sorting rules and assign 1-based ranks.

    Sorting Rules:
      1. overall_score (Descending)
      2. skill_score (Descending)
      3. experience_score (Descending)
      4. signal_score (Descending)
      5. candidate_id (Ascending)

    Parameters
    ----------
    ranked_candidates : list[RankedCandidate]

    Returns
    -------
    list[RankedCandidate]
        A new list containing the sorted and ranked candidates.
    """
    def sort_key(rc: RankedCandidate) -> tuple[float, float, float, float, str]:
        sb = rc.score_breakdown
        return (
            -sb.overall_score,
            -sb.skill_score,
            -sb.experience_score,
            -sb.signal_score,
            rc.candidate.candidate_id,
        )

    # Sort is stable in Python
    sorted_candidates = sorted(ranked_candidates, key=sort_key)

    return [
        replace(rc, rank=rank)
        for rank, rc in enumerate(sorted_candidates, start=1)
    ]


def select_top_candidates(
    ranked_candidates: list[RankedCandidate],
    top_k: int,
) -> list[RankedCandidate]:
    """
    Select the top K candidates from a ranked candidate list.

    Parameters
    ----------
    ranked_candidates : list[RankedCandidate]
    top_k : int

    Returns
    -------
    list[RankedCandidate]
    """
    return ranked_candidates[:top_k]
