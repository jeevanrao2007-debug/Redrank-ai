from __future__ import annotations

import math
from dataclasses import dataclass

from src.models import Candidate

# ---------------------------------------------------------------------------
# Normalization bounds — immutable module-level constants, not global state
# ---------------------------------------------------------------------------

# last_active_days: beyond this threshold the activity score floors at 0.0
_ACTIVITY_DECAY_DAYS: float = 365.0

# notice_period_days: beyond this threshold the notice score floors at 0.0
_NOTICE_MAX_DAYS: float = 180.0

# Maximum theoretical standard deviation for values in [0, 1]
# (achieved when half the values are 0.0 and half are 1.0)
_MAX_SIGNAL_STD: float = 0.5


# ---------------------------------------------------------------------------
# SignalMetrics dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SignalMetrics:
    """
    Normalized behavioral metrics derived exclusively from a Candidate's
    RedrobSignals.

    All fields are in [0.0, 1.0] unless noted otherwise.
    Contains no scores, weights, or ranking decisions.
    """

    # Direct signal normalizations
    response_rate_score: float    # how reliably the candidate responds to recruiters
    activity_score: float         # recency of platform activity
    availability_score: float     # whether candidate is open to work
    notice_score: float           # inversely proportional to notice_period_days
    relocation_score: float       # whether candidate is willing to relocate
    profile_quality_score: float  # completeness of the candidate profile
    github_score: float           # github activity, normalized

    # Derived composite metrics
    engagement_score: float       # mean of response_rate, activity, profile_quality
    consistency_score: float      # coherence across continuous engagement signals
    behavior_risk: float          # complement of mean positive engagement signals


# ---------------------------------------------------------------------------
# Public helper functions — all pure
# ---------------------------------------------------------------------------


def normalize_response_rate(candidate: Candidate) -> float:
    """
    Normalize the candidate's recruiter response rate to [0.0, 1.0].

    Clamps any out-of-range values that may arise from upstream data issues.

    Parameters
    ----------
    candidate : Candidate

    Returns
    -------
    float
        Normalized response rate in [0.0, 1.0].
    """
    return max(0.0, min(1.0, candidate.redrob_signals.recruiter_response_rate))


def calculate_activity_score(candidate: Candidate) -> float:
    """
    Convert last_active_days to a recency score in [0.0, 1.0].

    Score decays linearly from 1.0 (active today) to 0.0 at 365 days
    of inactivity. Values beyond 365 days floor at 0.0.

    Parameters
    ----------
    candidate : Candidate

    Returns
    -------
    float
        Activity recency score in [0.0, 1.0].
    """
    days: int = max(0, candidate.redrob_signals.last_active_days)
    return max(0.0, 1.0 - days / _ACTIVITY_DECAY_DAYS)


def calculate_notice_score(candidate: Candidate) -> float:
    """
    Convert notice_period_days to an availability score in [0.0, 1.0].

    Score decays linearly from 1.0 (immediate joiner, 0 days) to 0.0
    at 180 days. Values beyond 180 days floor at 0.0.

    Parameters
    ----------
    candidate : Candidate

    Returns
    -------
    float
        Notice period availability score in [0.0, 1.0].
    """
    days: int = max(0, candidate.redrob_signals.notice_period_days)
    return max(0.0, 1.0 - days / _NOTICE_MAX_DAYS)


def calculate_open_to_work_score(candidate: Candidate) -> float:
    """
    Map the open_to_work boolean flag to a numeric score.

    Parameters
    ----------
    candidate : Candidate

    Returns
    -------
    float
        1.0 if open to work, 0.0 otherwise.
    """
    return 1.0 if candidate.redrob_signals.open_to_work else 0.0


def calculate_relocation_score(candidate: Candidate) -> float:
    """
    Map the willing_to_relocate boolean flag to a numeric score.

    Parameters
    ----------
    candidate : Candidate

    Returns
    -------
    float
        1.0 if willing to relocate, 0.0 otherwise.
    """
    return 1.0 if candidate.redrob_signals.willing_to_relocate else 0.0


def calculate_profile_quality(candidate: Candidate) -> float:
    """
    Normalize profile_completeness to [0.0, 1.0].

    Clamps any out-of-range values that may arise from upstream data issues.

    Parameters
    ----------
    candidate : Candidate

    Returns
    -------
    float
        Profile quality score in [0.0, 1.0].
    """
    return max(0.0, min(1.0, candidate.redrob_signals.profile_completeness))


def calculate_github_activity(candidate: Candidate) -> float:
    """
    Normalize github_activity_score to [0.0, 1.0].

    Clamps any out-of-range values that may arise from upstream data issues.

    Parameters
    ----------
    candidate : Candidate

    Returns
    -------
    float
        GitHub activity score in [0.0, 1.0].
    """
    return max(0.0, min(1.0, candidate.redrob_signals.github_activity_score))


def calculate_engagement(candidate: Candidate) -> float:
    """
    Compute a platform engagement score as the unweighted mean of three
    independently normalized signals: response rate, activity recency,
    and profile completeness.

    This reflects how actively the candidate participates on the platform.

    Parameters
    ----------
    candidate : Candidate

    Returns
    -------
    float
        Engagement score in [0.0, 1.0].
    """
    response: float = normalize_response_rate(candidate)
    activity: float = calculate_activity_score(candidate)
    profile: float = calculate_profile_quality(candidate)
    return (response + activity + profile) / 3.0


def _calculate_consistency_score(candidate: Candidate) -> float:
    """
    Measure the coherence of four continuous behavioral signals.

    A candidate whose signals are all high (or all low) will have a low
    standard deviation and therefore a high consistency score. A candidate
    with contradictory signals (e.g., claims open_to_work but is inactive
    and unresponsive) will have a high std and a low consistency score.

    Formula:
        consistency = 1.0 - (std_dev / MAX_SIGNAL_STD)

    where MAX_SIGNAL_STD = 0.5 (the theoretical maximum for [0,1] values).

    Parameters
    ----------
    candidate : Candidate

    Returns
    -------
    float
        Signal consistency score in [0.0, 1.0].
    """
    signals: list[float] = [
        normalize_response_rate(candidate),
        calculate_activity_score(candidate),
        calculate_profile_quality(candidate),
        calculate_github_activity(candidate),
    ]
    n: int = len(signals)
    mean: float = sum(signals) / n
    variance: float = sum((s - mean) ** 2 for s in signals) / n
    std: float = math.sqrt(variance)
    return max(0.0, 1.0 - (std / _MAX_SIGNAL_STD))


def calculate_behavior_risk(candidate: Candidate) -> float:
    """
    Compute a behavioral risk indicator derived from disengagement signals.

    Risk is the complement of the unweighted mean of four engagement-related
    signals. A candidate with high availability, high responsiveness, recent
    activity, and a short notice period has near-zero risk.

    Parameters
    ----------
    candidate : Candidate

    Returns
    -------
    float
        Behavioral risk in [0.0, 1.0].
        0.0 = all engagement signals are strong.
        1.0 = all engagement signals indicate disengagement.
    """
    availability: float = calculate_open_to_work_score(candidate)
    response: float = normalize_response_rate(candidate)
    activity: float = calculate_activity_score(candidate)
    notice: float = calculate_notice_score(candidate)
    mean_positive: float = (availability + response + activity + notice) / 4.0
    return 1.0 - mean_positive


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def build_signal_metrics(candidate: Candidate) -> SignalMetrics:
    """
    Transform a Candidate's raw RedrobSignals into a SignalMetrics object.

    Each metric is independently computed by a dedicated pure helper.
    No scoring, ranking, or weighting is applied.

    Parameters
    ----------
    candidate : Candidate
        A fully constructed Candidate object.

    Returns
    -------
    SignalMetrics
        An immutable, normalized snapshot of all behavioral signals.
    """
    return SignalMetrics(
        response_rate_score=normalize_response_rate(candidate),
        activity_score=calculate_activity_score(candidate),
        availability_score=calculate_open_to_work_score(candidate),
        notice_score=calculate_notice_score(candidate),
        relocation_score=calculate_relocation_score(candidate),
        profile_quality_score=calculate_profile_quality(candidate),
        github_score=calculate_github_activity(candidate),
        engagement_score=calculate_engagement(candidate),
        consistency_score=_calculate_consistency_score(candidate),
        behavior_risk=calculate_behavior_risk(candidate),
    )
