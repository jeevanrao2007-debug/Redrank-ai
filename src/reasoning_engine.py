from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.models import JobRequirements
from src.ranking_engine import RankedCandidate


@dataclass(frozen=True)
class ReasoningResult:
    """
    Structured, deterministic explanation of a candidate's evaluation results.

    Attributes
    ----------
    summary : str
        A professional, recruiter-friendly summary of the candidate's fit (max 25 words).
    strengths : list[str]
        Bullet points detailing the candidate's positive matches and strong signals.
    weaknesses : list[str]
        Bullet points detailing missing requirements or potential risk areas.
    highlights : list[str]
        Special key callouts or exceptional qualifications of the candidate.
    """
    summary: str
    strengths: list[str]
    weaknesses: list[str]
    highlights: list[str]


def generate_reasoning(
    rc: RankedCandidate,
    job_req: JobRequirements,
) -> ReasoningResult:
    """
    Generate concise, deterministic recruiter-friendly explanations for a candidate.

    Guaranteed to be pure and deterministic. Never invents or hallucinates facts.

    Parameters
    ----------
    rc : RankedCandidate
    job_req : JobRequirements

    Returns
    -------
    ReasoningResult
    """
    # -------------------------------------------------------------------------
    # 1. Build Summary (Strictly <= 25 words)
    # -------------------------------------------------------------------------
    title = rc.candidate.current_title or "Candidate"
    if len(title.split()) > 3:
        title = " ".join(title.split()[:3])

    years = rc.feature_vector.years_experience
    req_match_pct = int(rc.feature_vector.required_skill_match_ratio * 100)

    summary_parts = [
        f"{title} with {years:.1f} years experience",
        f"matching {req_match_pct}% of required skills",
    ]

    traits: list[str] = []
    if rc.feature_vector.ai_skill_count > 0:
        traits.append(f"{rc.feature_vector.ai_skill_count} AI skills")
    if rc.signal_metrics.github_score >= 0.8:
        traits.append("high GitHub activity")
    elif rc.signal_metrics.response_rate_score >= 0.8:
        traits.append("excellent responsiveness")

    if traits:
        summary_parts.append(", ".join(traits))

    summary = ", ".join(summary_parts) + "."

    # Safe guard truncation at 25 words
    words = summary.split()
    if len(words) > 25:
        summary = " ".join(words[:24]) + "..."

    # -------------------------------------------------------------------------
    # 2. Build Strengths
    # -------------------------------------------------------------------------
    strengths: list[str] = []

    # Experience
    if 5.0 <= years <= 9.0:
        strengths.append(f"Has {years:.1f} years of experience, fitting the preferred 5-9 year range.")
    else:
        strengths.append(f"Has {years:.1f} years of relevant experience.")

    # Required Skills
    matched_req = [s for s in job_req.required_skills if s not in rc.feature_vector.missing_required_skills]
    if matched_req:
        skills_str = ", ".join(matched_req[:5])
        suffix = " and others" if len(matched_req) > 5 else ""
        strengths.append(f"Matched required skills: {skills_str}{suffix}.")

    # Preferred Skills
    matched_pref = [s for s in job_req.preferred_skills if s not in rc.feature_vector.missing_preferred_skills]
    if matched_pref:
        pref_str = ", ".join(matched_pref[:5])
        suffix = " and others" if len(matched_pref) > 5 else ""
        strengths.append(f"Matched preferred skills: {pref_str}{suffix}.")

    # AI specific skills
    if rc.feature_vector.ai_skill_count > 0:
        strengths.append(f"Demonstrates AI/ML capability with {rc.feature_vector.ai_skill_count} relevant skills.")

    # Behavioral Signals
    if rc.signal_metrics.response_rate_score >= 0.8:
        strengths.append(f"Strong recruiter responsiveness ({rc.feature_vector.recruiter_response_rate:.0%}).")
    if rc.signal_metrics.github_score >= 0.8:
        strengths.append("High public technical activity on GitHub.")

    # Leadership & Career
    if rc.feature_vector.leadership_score > 0.0:
        strengths.append("Shows leadership or supervisory experience in past roles.")
    if rc.feature_vector.promotion_score >= 0.8:
        strengths.append("Demonstrates consistent upward career progression.")

    # -------------------------------------------------------------------------
    # 3. Build Weaknesses
    # -------------------------------------------------------------------------
    weaknesses: list[str] = []

    # Missing required skills
    if rc.feature_vector.missing_required_skills:
        miss_req_str = ", ".join(rc.feature_vector.missing_required_skills[:5])
        suffix = " and others" if len(rc.feature_vector.missing_required_skills) > 5 else ""
        weaknesses.append(f"Missing required skills: {miss_req_str}{suffix}.")

    # Missing preferred skills
    if rc.feature_vector.missing_preferred_skills:
        miss_pref_str = ", ".join(rc.feature_vector.missing_preferred_skills[:5])
        suffix = " and others" if len(rc.feature_vector.missing_preferred_skills) > 5 else ""
        weaknesses.append(f"Missing preferred skills: {miss_pref_str}{suffix}.")

    # Low recruiter response
    if rc.signal_metrics.response_rate_score < 0.4:
        weaknesses.append(f"Low responsiveness to recruiters ({rc.feature_vector.recruiter_response_rate:.0%}).")

    # Notice period
    if rc.feature_vector.notice_period_days > 90:
        weaknesses.append(f"Long notice period ({rc.feature_vector.notice_period_days} days).")

    # Inactive profile
    if rc.feature_vector.last_active_days > 180:
        weaknesses.append(f"Inactive profile (last active {rc.feature_vector.last_active_days} days ago).")

    # Unrelated industry
    if rc.feature_vector.industry_match == 0.0 and job_req.preferred_industries:
        weaknesses.append("No experience in the target preferred industries.")

    # Integrity warning
    for warning in rc.integrity_report.warnings[:2]:
        weaknesses.append(f"Integrity check warning: {warning}")

    # -------------------------------------------------------------------------
    # 4. Build Highlights
    # -------------------------------------------------------------------------
    highlights: list[str] = []

    if rc.feature_vector.required_skill_match_ratio == 1.0:
        highlights.append("Matches 100% of required skills.")

    if rc.feature_vector.open_to_work and rc.feature_vector.notice_period_days == 0:
        highlights.append("Immediate availability with 0-day notice period.")

    if rc.feature_vector.retrieval_system_count > 0 or rc.feature_vector.vector_database_count > 0:
        highlights.append("Demonstrated experience with production vector databases or retrieval systems.")

    if rc.integrity_report.risk_level == "CLEAN":
        highlights.append("Profile verified with zero integrity or behavior warnings.")

    if rc.feature_vector.willing_to_relocate and not rc.feature_vector.location_match:
        highlights.append("Open to relocation for this opportunity.")

    return ReasoningResult(
        summary=summary,
        strengths=strengths,
        weaknesses=weaknesses,
        highlights=highlights,
    )


def generate_submission_reason(rc: RankedCandidate) -> str:
    """
    Generate a single-line reason string for the candidate.

    Maximum 120 characters. Specifically formatted for the submission CSV.

    Parameters
    ----------
    rc : RankedCandidate

    Returns
    -------
    str
    """
    years = rc.feature_vector.years_experience
    title = rc.candidate.current_title or "Engineer"
    if len(title) > 25:
        title = title[:22] + "..."

    ai_skills = rc.feature_vector.ai_skill_count
    resp = rc.feature_vector.recruiter_response_rate
    gh = rc.feature_vector.github_activity_score

    gh_level = "high" if gh >= 0.7 else "medium" if gh >= 0.3 else "low"

    reason = f"{years:.1f} yrs {title}; {ai_skills} AI skills; response rate {resp:.2f}; GitHub score {gh_level}."

    # Enforce strict 120 char ceiling
    if len(reason) > 120:
        reason = reason[:117] + "..."

    return reason
