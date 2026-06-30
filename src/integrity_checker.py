from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Optional

from src.models import Candidate, CareerEntry

# ---------------------------------------------------------------------------
# Internal type alias
# ---------------------------------------------------------------------------

# Each check returns (flags, warnings): flags are machine-readable codes,
# warnings are human-readable explanations.
_CheckResult = tuple[list[str], list[str]]

# ---------------------------------------------------------------------------
# Immutable module-level constants
# ---------------------------------------------------------------------------

# Total number of independent checks — used to compute integrity_score
_TOTAL_CHECKS: int = 10

# Maximum allowable gap between declared and computed career span (years)
_EXPERIENCE_TOLERANCE_YEARS: float = 3.0

# Overlap that triggers a FLAG (vs a lower-threshold WARNING)
_OVERLAP_FLAG_DAYS: int = 90
_OVERLAP_WARN_DAYS: int = 30

# Earliest plausible employment start year for any living candidate
_MIN_PLAUSIBLE_YEAR: int = 1950

# Implausibly long single-employer tenure
_MAX_SINGLE_TENURE_YEARS: float = 40.0

# Minimum realistic time (months) between seniority-level jumps
_MIN_PROMOTION_MONTHS: float = 6.0

# Seniority jump size (levels) required to trigger the promotion check
_SENIORITY_JUMP_THRESHOLD: int = 3

# Behavioral signal thresholds
_HIGH_GITHUB_THRESHOLD: float = 0.8
_VERY_INACTIVE_DAYS: int = 200
_OPEN_INACTIVE_THRESHOLD_DAYS: int = 180
_LOW_RESPONSE_RATE: float = 0.2

# AI title keywords (single tokens matched against lowercase title)
_AI_TITLE_KEYWORDS: frozenset[str] = frozenset({
    "ai", "ml", "machine learning", "data scientist", "data science",
    "deep learning", "nlp", "llm", "artificial intelligence",
    "computer vision", "mlops",
})

# AI skill keywords (matched against lowercase skills)
_AI_SKILL_KEYWORDS: frozenset[str] = frozenset({
    "machine learning", "deep learning", "neural network", "artificial intelligence",
    "nlp", "natural language processing", "computer vision", "reinforcement learning",
    "transformers", "bert", "gpt", "llm", "tensorflow", "pytorch", "keras",
    "scikit-learn", "sklearn", "xgboost", "lightgbm", "hugging face", "langchain",
    "openai", "anthropic", "generative ai", "genai", "mlops", "fine-tuning",
    "prompt engineering", "huggingface",
})

# Seniority map: keyword → numeric level (higher = more senior)
_SENIORITY_MAP: tuple[tuple[tuple[str, ...], int], ...] = (
    (("ceo", "cto", "coo", "ciso", "chief", "president"),     7),
    (("vp", "vice president", "partner", "fellow"),            6),
    (("director", "principal"),                                5),
    (("manager", "lead", "head", "staff"),                     4),
    (("senior", "sr."),                                        3),
    (("associate",),                                           2),
    (("junior", "jr.", "intern", "trainee"),                   1),
)
_DEFAULT_SENIORITY: int = 2


# ---------------------------------------------------------------------------
# IntegrityReport dataclass
# ---------------------------------------------------------------------------


@dataclass
class IntegrityReport:
    """
    The output of the integrity checking pipeline for a single Candidate.

    Contains no scores, weights, or ranking decisions.
    Consumers decide what to do with the findings.

    Attributes
    ----------
    integrity_score : float
        Fraction of checks that produced no flags. Range [0.0, 1.0].
        1.0 = all checks passed; 0.0 = every check flagged an issue.
    risk_level : str
        Categorical summary: "CLEAN", "LOW", "MEDIUM", or "HIGH".
    flags : list[str]
        Machine-readable unique flag codes raised by one or more checks.
    warnings : list[str]
        Human-readable explanations for each flag or anomaly detected.
    """

    integrity_score: float
    risk_level: str
    flags: list[str]
    warnings: list[str]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _assign_seniority(title: str) -> int:
    """Map a job title to a numeric seniority level."""
    title_lower = title.lower()
    for keywords, level in _SENIORITY_MAP:
        if any(kw in title_lower for kw in keywords):
            return level
    return _DEFAULT_SENIORITY


def _tenure_days(entry: CareerEntry, today: date) -> int:
    """Return the clamped tenure of a career entry in days."""
    end = entry.end_date if entry.end_date is not None else today
    return max(0, (end - entry.start_date).days)


def _determine_risk_level(flag_count: int) -> str:
    """Categorize overall risk from the number of unique flags raised."""
    if flag_count == 0:
        return "CLEAN"
    if flag_count <= 2:
        return "LOW"
    if flag_count <= 4:
        return "MEDIUM"
    return "HIGH"


def _has_ai_skills(skills: list[str]) -> bool:
    """Return True if any skill in the list matches a known AI/ML keyword."""
    normalized = {s.lower().strip() for s in skills}
    return any(
        any(kw in skill or skill in kw for kw in _AI_SKILL_KEYWORDS)
        for skill in normalized
    )


# ---------------------------------------------------------------------------
# Independent check functions — all pure, all return (flags, warnings)
# ---------------------------------------------------------------------------


def check_experience_consistency(candidate: Candidate) -> _CheckResult:
    """
    Compare declared years_of_experience to the actual career span
    (earliest start_date to latest end_date in career_history).

    Flags EXPERIENCE_INCONSISTENCY when the declared experience exceeds
    the computable career span by more than the tolerance threshold.

    A declared value *lower* than the career span is not flagged —
    career gaps are normal and legitimate.
    """
    flags: list[str] = []
    warnings: list[str] = []

    if not candidate.career_history:
        return flags, warnings

    today = date.today()
    start_dates = [e.start_date for e in candidate.career_history]
    end_dates = [
        e.end_date if e.end_date is not None else today
        for e in candidate.career_history
    ]

    earliest_start = min(start_dates)
    latest_end = max(end_dates)
    career_span_years = max(0, (latest_end - earliest_start).days) / 365.25
    declared = float(candidate.years_of_experience)

    if declared > career_span_years + _EXPERIENCE_TOLERANCE_YEARS:
        flags.append("EXPERIENCE_INCONSISTENCY")
        warnings.append(
            f"Declared experience ({declared:.1f} yrs) exceeds computable career span "
            f"({career_span_years:.1f} yrs) by "
            f"{declared - career_span_years:.1f} yrs "
            f"(tolerance: {_EXPERIENCE_TOLERANCE_YEARS:.1f} yrs)."
        )

    return flags, warnings


def check_overlapping_jobs(candidate: Candidate) -> _CheckResult:
    """
    Detect employment periods that overlap between consecutive career entries.

    Overlaps > 30 days generate a warning.
    Overlaps > 90 days also raise the OVERLAPPING_EMPLOYMENT flag.

    Note: short overlaps are common during job transitions and are
    treated as warnings only.
    """
    flags: list[str] = []
    warnings: list[str] = []

    if len(candidate.career_history) < 2:
        return flags, warnings

    today = date.today()
    sorted_entries = sorted(candidate.career_history, key=lambda e: e.start_date)

    for i in range(len(sorted_entries) - 1):
        current = sorted_entries[i]
        nxt = sorted_entries[i + 1]

        current_end = current.end_date if current.end_date is not None else today

        if current_end <= nxt.start_date:
            continue

        overlap_days = (current_end - nxt.start_date).days
        overlap_months = round(overlap_days / 30.44, 1)
        message = (
            f"Employment at '{current.company}' ({current.title}) and "
            f"'{nxt.company}' ({nxt.title}) overlap by {overlap_months} months."
        )

        if overlap_days >= _OVERLAP_FLAG_DAYS:
            if "OVERLAPPING_EMPLOYMENT" not in flags:
                flags.append("OVERLAPPING_EMPLOYMENT")
            warnings.append(message)
        elif overlap_days >= _OVERLAP_WARN_DAYS:
            warnings.append(f"Minor overlap (< 3 months): {message}")

    return flags, warnings


def check_future_dates(candidate: Candidate) -> _CheckResult:
    """
    Detect career entries with start or end dates in the future.

    A future start_date is always suspicious.
    A future end_date on a role that has already started is also anomalous
    (a current role should have end_date = None, not a future date).
    """
    flags: list[str] = []
    warnings: list[str] = []

    today = date.today()

    for entry in candidate.career_history:
        if entry.start_date > today:
            if "FUTURE_DATE" not in flags:
                flags.append("FUTURE_DATE")
            warnings.append(
                f"Career entry at '{entry.company}' ({entry.title}) has a future "
                f"start date: {entry.start_date}."
            )

        if entry.end_date is not None and entry.end_date > today:
            if "FUTURE_DATE" not in flags:
                flags.append("FUTURE_DATE")
            warnings.append(
                f"Career entry at '{entry.company}' ({entry.title}) has a future "
                f"end date: {entry.end_date}. Current roles should have end_date = null."
            )

    return flags, warnings


def check_invalid_date_ranges(candidate: Candidate) -> _CheckResult:
    """
    Detect career entries where end_date precedes start_date.

    This is always a data error and is flagged unconditionally.
    """
    flags: list[str] = []
    warnings: list[str] = []

    for entry in candidate.career_history:
        if entry.end_date is not None and entry.end_date < entry.start_date:
            if "INVALID_DATE_RANGE" not in flags:
                flags.append("INVALID_DATE_RANGE")
            warnings.append(
                f"Career entry at '{entry.company}' ({entry.title}) has end date "
                f"{entry.end_date} before start date {entry.start_date}."
            )

    return flags, warnings


def check_unrealistic_promotions(candidate: Candidate) -> _CheckResult:
    """
    Detect seniority jumps of 3 or more levels within fewer than 6 months.

    Consecutive entries are sorted chronologically. Seniority is assigned
    by matching title keywords to known seniority levels.

    Example: 'Junior Developer' → 'CTO' in 2 months triggers this flag.
    """
    flags: list[str] = []
    warnings: list[str] = []

    if len(candidate.career_history) < 2:
        return flags, warnings

    sorted_entries = sorted(candidate.career_history, key=lambda e: e.start_date)

    for i in range(len(sorted_entries) - 1):
        current = sorted_entries[i]
        nxt = sorted_entries[i + 1]

        current_level = _assign_seniority(current.title)
        next_level = _assign_seniority(nxt.title)
        jump = next_level - current_level

        if jump < _SENIORITY_JUMP_THRESHOLD:
            continue

        gap_months = (nxt.start_date - current.start_date).days / 30.44

        if gap_months < _MIN_PROMOTION_MONTHS:
            if "UNREALISTIC_PROMOTION" not in flags:
                flags.append("UNREALISTIC_PROMOTION")
            warnings.append(
                f"Seniority jump of {jump} levels from '{current.title}' to "
                f"'{nxt.title}' occurred in {gap_months:.1f} months "
                f"(minimum expected: {_MIN_PROMOTION_MONTHS:.0f} months)."
            )

    return flags, warnings


def check_company_timeline(candidate: Candidate) -> _CheckResult:
    """
    Detect implausible company employment timelines using heuristics.

    Checks performed (no external company database required):
      1. Employment start_date before the minimum plausible year (1950).
      2. Single-employer tenure exceeding 40 years.

    These indicate data entry errors rather than legitimate career history.
    """
    flags: list[str] = []
    warnings: list[str] = []

    today = date.today()

    for entry in candidate.career_history:
        if entry.start_date.year < _MIN_PLAUSIBLE_YEAR:
            if "IMPLAUSIBLE_COMPANY_TIMELINE" not in flags:
                flags.append("IMPLAUSIBLE_COMPANY_TIMELINE")
            warnings.append(
                f"Employment at '{entry.company}' starts in {entry.start_date.year}, "
                f"before the minimum plausible year ({_MIN_PLAUSIBLE_YEAR})."
            )
            continue

        tenure_years = _tenure_days(entry, today) / 365.25
        if tenure_years > _MAX_SINGLE_TENURE_YEARS:
            if "IMPLAUSIBLE_COMPANY_TIMELINE" not in flags:
                flags.append("IMPLAUSIBLE_COMPANY_TIMELINE")
            warnings.append(
                f"Tenure at '{entry.company}' ({entry.title}) spans "
                f"{tenure_years:.1f} years, exceeding the plausible maximum of "
                f"{_MAX_SINGLE_TENURE_YEARS:.0f} years."
            )

    return flags, warnings


def check_skill_claim_consistency(candidate: Candidate) -> _CheckResult:
    """
    Detect AI/ML job titles that are not supported by any recognizable AI/ML skills.

    A candidate with 2+ years of experience, an AI/ML title, and zero
    AI/ML skills in their skill list is flagged as SKILL_TITLE_MISMATCH.

    Candidates with < 2 years experience are excluded (career starters
    may legitimately be learning).
    """
    flags: list[str] = []
    warnings: list[str] = []

    title_lower = candidate.current_title.lower()
    has_ai_title = any(kw in title_lower for kw in _AI_TITLE_KEYWORDS)

    if not has_ai_title:
        return flags, warnings

    if candidate.years_of_experience < 2.0:
        return flags, warnings

    if not _has_ai_skills(candidate.skills):
        flags.append("SKILL_TITLE_MISMATCH")
        warnings.append(
            f"Candidate holds an AI/ML title ('{candidate.current_title}') with "
            f"{candidate.years_of_experience:.1f} years of experience, but no "
            f"recognizable AI/ML skills were detected in their skill list."
        )

    return flags, warnings


def check_missing_core_information(candidate: Candidate) -> _CheckResult:
    """
    Detect absence of core profile fields required for meaningful evaluation.

    Checks:
      - current_title is blank or trivially short (< 2 characters).
      - years_of_experience is zero AND career_history is empty.
      - skills list is empty.
    """
    flags: list[str] = []
    warnings: list[str] = []

    issues: list[str] = []

    if not candidate.current_title or len(candidate.current_title.strip()) < 2:
        issues.append("current_title is absent or too short to be meaningful")

    if candidate.years_of_experience <= 0.0 and not candidate.career_history:
        issues.append(
            "years_of_experience is zero and career_history is empty — "
            "no evidence of work history"
        )

    if not candidate.skills:
        issues.append("skill list is empty")

    if issues:
        flags.append("MISSING_CORE_INFORMATION")
        for issue in issues:
            warnings.append(f"Missing core information: {issue}.")

    return flags, warnings


def check_duplicate_entries(candidate: Candidate) -> _CheckResult:
    """
    Detect duplicate career records within the candidate's history.

    Two entries are considered duplicates if they share the same
    (company, title, start_date) triple after case-normalization.
    """
    flags: list[str] = []
    warnings: list[str] = []

    seen: set[tuple[str, str, date]] = set()

    for entry in candidate.career_history:
        key = (
            entry.company.lower().strip(),
            entry.title.lower().strip(),
            entry.start_date,
        )
        if key in seen:
            if "DUPLICATE_CAREER_ENTRY" not in flags:
                flags.append("DUPLICATE_CAREER_ENTRY")
            warnings.append(
                f"Duplicate career entry detected: '{entry.title}' at "
                f"'{entry.company}' starting {entry.start_date}."
            )
        else:
            seen.add(key)

    return flags, warnings


def check_behavior_consistency(candidate: Candidate) -> _CheckResult:
    """
    Flag unusual or contradictory combinations of behavioral signals.

    Checked combinations:
      1. High GitHub activity score but very long platform inactivity.
      2. Open to work but no platform activity in the last 6 months.
      3. Open to work but very low recruiter response rate.
      4. Zero-day notice period but not marked as open to work.

    Each pattern is documented as a separate warning under the shared
    INCONSISTENT_BEHAVIOR_SIGNALS flag.
    """
    flags: list[str] = []
    warnings: list[str] = []

    s = candidate.redrob_signals
    issues: list[str] = []

    if (
        s.github_activity_score >= _HIGH_GITHUB_THRESHOLD
        and s.last_active_days > _VERY_INACTIVE_DAYS
    ):
        issues.append(
            f"GitHub activity score is high ({s.github_activity_score:.2f}) but "
            f"the candidate has been platform-inactive for {s.last_active_days} days."
        )

    if s.open_to_work and s.last_active_days > _OPEN_INACTIVE_THRESHOLD_DAYS:
        issues.append(
            f"Candidate is marked 'open to work' but has been inactive for "
            f"{s.last_active_days} days — longer than the {_OPEN_INACTIVE_THRESHOLD_DAYS}-day threshold."
        )

    if s.open_to_work and s.recruiter_response_rate < _LOW_RESPONSE_RATE:
        issues.append(
            f"Candidate is marked 'open to work' but has a very low recruiter "
            f"response rate ({s.recruiter_response_rate:.2f})."
        )

    if not s.open_to_work and s.notice_period_days == 0:
        issues.append(
            "Candidate has a zero-day notice period but is not marked as open to work."
        )

    if issues:
        flags.append("INCONSISTENT_BEHAVIOR_SIGNALS")
        warnings.extend(issues)

    return flags, warnings


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def build_integrity_report(candidate: Candidate) -> IntegrityReport:
    """
    Run all integrity checks against a Candidate and produce an IntegrityReport.

    Each check is independent. Results are aggregated into a single report
    containing deduplicated flags, all warnings, a summary integrity_score,
    and a categorical risk_level.

    No candidates are removed. The report is evidence only.

    Parameters
    ----------
    candidate : Candidate
        A fully constructed Candidate object.

    Returns
    -------
    IntegrityReport
        Aggregated findings from all integrity checks.
    """
    all_flags: list[str] = []
    all_warnings: list[str] = []

    checks: list[_CheckResult] = [
        check_experience_consistency(candidate),
        check_overlapping_jobs(candidate),
        check_future_dates(candidate),
        check_invalid_date_ranges(candidate),
        check_unrealistic_promotions(candidate),
        check_company_timeline(candidate),
        check_skill_claim_consistency(candidate),
        check_missing_core_information(candidate),
        check_duplicate_entries(candidate),
        check_behavior_consistency(candidate),
    ]

    for flags, warnings in checks:
        all_flags.extend(flags)
        all_warnings.extend(warnings)

    # Deduplicate flags while preserving discovery order
    seen_flags: set[str] = set()
    unique_flags: list[str] = []
    for flag in all_flags:
        if flag not in seen_flags:
            seen_flags.add(flag)
            unique_flags.append(flag)

    integrity_score: float = round(
        max(0.0, 1.0 - len(unique_flags) / _TOTAL_CHECKS), 4
    )
    risk_level: str = _determine_risk_level(len(unique_flags))

    return IntegrityReport(
        integrity_score=integrity_score,
        risk_level=risk_level,
        flags=unique_flags,
        warnings=all_warnings,
    )
