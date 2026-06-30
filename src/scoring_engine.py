from __future__ import annotations

from dataclasses import dataclass

from src.feature_engineering import FeatureVector
from src.integrity_checker import IntegrityReport
from src.signal_engine import SignalMetrics

# ---------------------------------------------------------------------------
# Exact scoring weights — must sum to 1.00
# ---------------------------------------------------------------------------

_W_SKILL: float = 0.35
_W_EXPERIENCE: float = 0.20
_W_CAREER: float = 0.15
_W_SIGNAL: float = 0.15
_W_INTEGRITY: float = 0.10
_W_LOCATION: float = 0.03
_W_EDUCATION: float = 0.02

# Sanity assertion evaluated once at import time
assert abs(
    _W_SKILL + _W_EXPERIENCE + _W_CAREER + _W_SIGNAL
    + _W_INTEGRITY + _W_LOCATION + _W_EDUCATION - 1.0
) < 1e-9, "Scoring weights must sum to exactly 1.0"

# ---------------------------------------------------------------------------
# Experience band constants
# ---------------------------------------------------------------------------

_EXP_IDEAL_MIN: float = 5.0      # lower bound of the preferred experience band (years)
_EXP_IDEAL_MAX: float = 9.0      # upper bound of the preferred experience band (years)
_EXP_OVER_DECAY: float = 0.03    # score reduction per year beyond the ideal upper bound
_EXP_SMALL_DIFF: float = 1.0     # job-midpoint deviation below which no penalty applies
_EXP_LARGE_DIFF: float = 3.0     # job-midpoint deviation above which a strong penalty applies
_EXP_SMALL_PENALTY: float = 0.05
_EXP_LARGE_PENALTY: float = 0.15

# ---------------------------------------------------------------------------
# Skill score sub-weights and AI bonus caps
# ---------------------------------------------------------------------------

_SKILL_W_REQUIRED: float = 0.70
_SKILL_W_PREFERRED: float = 0.30
_SKILL_AI_COUNT_DIVISOR: float = 5.0       # ai_skill_count normalizer
_SKILL_VECTOR_DIVISOR: float = 2.0         # vector_database_count normalizer
_SKILL_RETRIEVAL_DIVISOR: float = 2.0      # retrieval_system_count normalizer
_SKILL_AI_BONUS_MAX: float = 0.10          # maximum total AI-skill bonus

# ---------------------------------------------------------------------------
# Career score sub-weights
# ---------------------------------------------------------------------------

_CAREER_W_RELEVANCE: float = 0.55
_CAREER_W_STABILITY: float = 0.20
_CAREER_TECHNICAL_CAP: float = 0.20       # maximum technical-specialty bonus
_CAREER_W_PROGRESSION: float = 0.05
_CAREER_HOPPING_FACTOR: float = 0.10      # maximum reduction from job hopping

# ---------------------------------------------------------------------------
# Signal score sub-weights
# ---------------------------------------------------------------------------

_SIG_W_RESPONSE: float = 0.25
_SIG_W_ACTIVITY: float = 0.20
_SIG_W_AVAILABILITY: float = 0.20
_SIG_W_NOTICE: float = 0.10
_SIG_W_GITHUB: float = 0.10
_SIG_W_PROFILE: float = 0.10
_SIG_W_RELOCATION: float = 0.05
_SIG_RISK_FACTOR: float = 0.10            # maximum reduction from behavior_risk

# ---------------------------------------------------------------------------
# Location score constants
# ---------------------------------------------------------------------------

_LOC_RELOCATION_BONUS: float = 0.25      # partial credit when location does not match

# ---------------------------------------------------------------------------
# ScoreBreakdown dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScoreBreakdown:
    """
    Immutable, deterministic score breakdown for a single candidate.

    All component scores and the overall score are in [0.0, 1.0].
    No ranking, sorting, or candidate-removal logic is performed here.

    Attributes
    ----------
    overall_score : float
        Weighted combination of all component scores. Primary sort key.
    skill_score : float
        Degree of skill match against required and preferred skills,
        boosted by AI/ML-specific expertise.
    experience_score : float
        Fit within the preferred experience band (5–9 yrs) and the job's
        declared experience range.
    career_score : float
        Career trajectory relevance, stability, technical specialty depth,
        and seniority progression.
    signal_score : float
        Platform behavioral signals: responsiveness, activity, availability,
        profile completeness, and GitHub activity.
    integrity_score : float
        Pre-computed integrity score from IntegrityReport; reflects how
        trustworthy and self-consistent the candidate's data is.
    location_score : float
        Location match with preferred cities, augmented by relocation
        willingness.
    education_score : float
        Highest detected degree level and certifications.
    """

    overall_score: float
    skill_score: float
    experience_score: float
    career_score: float
    signal_score: float
    integrity_score: float
    location_score: float
    education_score: float


# ---------------------------------------------------------------------------
# Component scoring functions — all pure, no side effects
# ---------------------------------------------------------------------------


def calculate_skill_score(fv: FeatureVector) -> float:
    """
    Score the candidate's skill match against job requirements.

    Required skills carry 70% of the base weight; preferred skills carry 30%.
    When no required skills are defined (ratio = 0 and no missing required
    skills), the full weight falls on preferred skills.

    AI/ML-specific skills — including vector databases, retrieval systems,
    embeddings, and evaluation frameworks — contribute a bonus capped at
    0.10 (10 percentage points).

    Parameters
    ----------
    fv : FeatureVector

    Returns
    -------
    float
        Skill score in [0.0, 1.0].
    """
    # Detect whether the job had any required skills defined
    has_required_skills: bool = (
        fv.required_skill_match_ratio > 0.0
        or len(fv.missing_required_skills) > 0
    )

    if has_required_skills:
        base = (
            _SKILL_W_REQUIRED * fv.required_skill_match_ratio
            + _SKILL_W_PREFERRED * fv.preferred_skill_match_ratio
        )
    else:
        # No required skills defined — rely entirely on preferred skills
        base = fv.preferred_skill_match_ratio

    # AI/ML technical expertise bonuses
    ai_bonus: float = min(fv.ai_skill_count / _SKILL_AI_COUNT_DIVISOR, 1.0) * 0.04
    vector_bonus: float = min(fv.vector_database_count / _SKILL_VECTOR_DIVISOR, 1.0) * 0.02
    retrieval_bonus: float = min(fv.retrieval_system_count / _SKILL_RETRIEVAL_DIVISOR, 1.0) * 0.02
    embedding_bonus: float = 0.01 if fv.embedding_experience else 0.0
    eval_bonus: float = 0.01 if fv.evaluation_framework_experience else 0.0

    ai_total: float = min(
        ai_bonus + vector_bonus + retrieval_bonus + embedding_bonus + eval_bonus,
        _SKILL_AI_BONUS_MAX,
    )

    return min(1.0, base + ai_total)


def calculate_experience_score(fv: FeatureVector) -> float:
    """
    Score how well the candidate's experience aligns with the preferred band.

    Ideal band: 5–9 years of experience → 1.0.
    Under-experienced candidates (<5 yrs): linear decay to 0.0 at 0 years.
    Over-experienced candidates (>9 yrs): gentle 3%-per-year decay beyond 9.

    A secondary adjustment penalizes candidates who deviate significantly
    from the job's declared experience midpoint:
      - |diff| ≤ 1 year → no adjustment
      - |diff| ≤ 3 years → −0.05
      - |diff| > 3 years → −0.15

    Result is clamped to [0.0, 1.0].

    Parameters
    ----------
    fv : FeatureVector

    Returns
    -------
    float
        Experience score in [0.0, 1.0].
    """
    years: float = fv.years_experience

    if _EXP_IDEAL_MIN <= years <= _EXP_IDEAL_MAX:
        base: float = 1.0
    elif years < _EXP_IDEAL_MIN:
        # Linear decay from 0 yrs (0.0) to 5 yrs (1.0)
        base = years / _EXP_IDEAL_MIN
    else:
        # Gentle decay beyond 9 years; over-experienced is acceptable, not ideal
        excess: float = years - _EXP_IDEAL_MAX
        base = max(0.0, 1.0 - excess * _EXP_OVER_DECAY)

    # Job-relative fit: how far from the job's experience midpoint
    abs_diff: float = abs(fv.experience_difference)
    if abs_diff <= _EXP_SMALL_DIFF:
        job_fit_penalty: float = 0.0
    elif abs_diff <= _EXP_LARGE_DIFF:
        job_fit_penalty = _EXP_SMALL_PENALTY
    else:
        job_fit_penalty = _EXP_LARGE_PENALTY

    return max(0.0, min(1.0, base - job_fit_penalty))


def calculate_career_score(fv: FeatureVector) -> float:
    """
    Score the candidate's career trajectory relevance and technical depth.

    Components:
      - Career relevance (55%): how closely past titles match the target role.
      - Career stability (20%): average tenure normalized against 3 years.
      - Technical specialty bonuses (up to 20%): awarded for expertise in
        retrieval systems, vector databases, embeddings, and evaluation
        frameworks — domains highly relevant to AI engineering roles.
      - Seniority progression (5%): reward for consistent upward trajectory.

    Job-hopping (high fraction of short stints) reduces the score by up to 10%.

    Parameters
    ----------
    fv : FeatureVector

    Returns
    -------
    float
        Career score in [0.0, 1.0].
    """
    relevance_component: float = _CAREER_W_RELEVANCE * fv.career_relevance_score
    stability_component: float = _CAREER_W_STABILITY * fv.career_stability_score
    progression_component: float = _CAREER_W_PROGRESSION * fv.promotion_score

    # Technical specialty bonuses
    retrieval_bonus: float = min(fv.retrieval_system_count / 3.0, 1.0) * 0.07
    vector_bonus: float = min(fv.vector_database_count / 2.0, 1.0) * 0.05
    embedding_bonus: float = 0.04 if fv.embedding_experience else 0.0
    eval_bonus: float = 0.04 if fv.evaluation_framework_experience else 0.0
    technical_bonus: float = min(
        retrieval_bonus + vector_bonus + embedding_bonus + eval_bonus,
        _CAREER_TECHNICAL_CAP,
    )

    base: float = (
        relevance_component
        + stability_component
        + technical_bonus
        + progression_component
    )

    # Job hopping reduces the career score proportionally
    hopping_reduction: float = fv.job_hopping_score * _CAREER_HOPPING_FACTOR

    return max(0.0, min(1.0, base - hopping_reduction))


def calculate_signal_score(signals: SignalMetrics) -> float:
    """
    Score the candidate's behavioral engagement from normalized SignalMetrics.

    Only SignalMetrics fields are accessed — no raw candidate data.

    Signal contributions:
      Response rate     25% — reliability with recruiters
      Activity          20% — recency on the platform
      Availability      20% — open-to-work status
      Notice period     10% — speed of availability
      GitHub activity   10% — technical public presence
      Profile quality   10% — completeness of profile
      Relocation        5%  — geographic flexibility

    Behavior risk (from SignalMetrics.behavior_risk) reduces the score by
    up to 10% when signals are contradictory or disengaged.

    Parameters
    ----------
    signals : SignalMetrics

    Returns
    -------
    float
        Signal score in [0.0, 1.0].
    """
    base: float = (
        _SIG_W_RESPONSE    * signals.response_rate_score
        + _SIG_W_ACTIVITY    * signals.activity_score
        + _SIG_W_AVAILABILITY * signals.availability_score
        + _SIG_W_NOTICE      * signals.notice_score
        + _SIG_W_GITHUB      * signals.github_score
        + _SIG_W_PROFILE     * signals.profile_quality_score
        + _SIG_W_RELOCATION  * signals.relocation_score
    )

    risk_reduction: float = signals.behavior_risk * _SIG_RISK_FACTOR

    return max(0.0, min(1.0, base - risk_reduction))


def calculate_integrity_score(report: IntegrityReport) -> float:
    """
    Derive the integrity component score from a pre-computed IntegrityReport.

    The integrity_score is never recomputed here; it is used directly.
    Clamping ensures safety against unexpected upstream values.

    Parameters
    ----------
    report : IntegrityReport

    Returns
    -------
    float
        Integrity score in [0.0, 1.0].
    """
    return max(0.0, min(1.0, report.integrity_score))


def calculate_location_score(fv: FeatureVector, signals: SignalMetrics) -> float:
    """
    Score location fit against preferred cities.

    A direct location match yields 1.0.
    Willingness to relocate provides partial credit (0.25) when the
    candidate's city does not match any preferred location.
    Combined, the score is capped at 1.0.

    Parameters
    ----------
    fv : FeatureVector
    signals : SignalMetrics

    Returns
    -------
    float
        Location score in [0.0, 1.0].
    """
    base: float = 1.0 if fv.location_match else 0.0
    relocation_bonus: float = signals.relocation_score * _LOC_RELOCATION_BONUS
    return min(1.0, base + relocation_bonus)


def calculate_education_score(fv: FeatureVector) -> float:
    """
    Score education and certification level.

    Degree level carries 70% of the weight; certifications carry 30%.
    The education_score field in FeatureVector already reflects the highest
    detected degree on a [0.0, 1.0] scale (PhD=1.0 → Diploma=0.2).

    Parameters
    ----------
    fv : FeatureVector

    Returns
    -------
    float
        Education score in [0.0, 1.0].
    """
    return max(0.0, min(1.0,
        0.70 * fv.education_score + 0.30 * fv.certification_score
    ))


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def calculate_overall_score(
    fv: FeatureVector,
    signals: SignalMetrics,
    report: IntegrityReport,
) -> ScoreBreakdown:
    """
    Combine all component scores into a deterministic ScoreBreakdown.

    Each component is computed independently by its dedicated pure function,
    then combined using the exact weights specified for this challenge:

        Skill Match              35%
        Experience Match         20%
        Career Relevance         15%
        Behavior Signals         15%
        Integrity                10%
        Location Match            3%
        Education & Certs         2%

    The function is fully deterministic: identical inputs always produce
    identical outputs. No randomness, hidden state, or network calls.

    Parameters
    ----------
    fv : FeatureVector
        Pre-computed feature vector for the candidate against the job.
    signals : SignalMetrics
        Pre-computed normalized behavioral signal metrics.
    report : IntegrityReport
        Pre-computed integrity report for the candidate.

    Returns
    -------
    ScoreBreakdown
        Immutable breakdown containing the overall score and all components.
    """
    skill: float = calculate_skill_score(fv)
    experience: float = calculate_experience_score(fv)
    career: float = calculate_career_score(fv)
    signal: float = calculate_signal_score(signals)
    integrity: float = calculate_integrity_score(report)
    location: float = calculate_location_score(fv, signals)
    education: float = calculate_education_score(fv)

    overall: float = max(0.0, min(1.0,
        _W_SKILL      * skill
        + _W_EXPERIENCE * experience
        + _W_CAREER     * career
        + _W_SIGNAL     * signal
        + _W_INTEGRITY  * integrity
        + _W_LOCATION   * location
        + _W_EDUCATION  * education
    ))

    return ScoreBreakdown(
        overall_score=round(overall, 6),
        skill_score=round(skill, 6),
        experience_score=round(experience, 6),
        career_score=round(career, 6),
        signal_score=round(signal, 6),
        integrity_score=round(integrity, 6),
        location_score=round(location, 6),
        education_score=round(education, 6),
    )
