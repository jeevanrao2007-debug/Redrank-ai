from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Optional


@dataclass(frozen=True)
class JobRequirements:
    role: str
    required_skills: list[str]
    preferred_skills: list[str]
    minimum_experience: float
    maximum_experience: float
    preferred_locations: list[str]
    preferred_industries: list[str]
    preferred_job_titles: list[str]
    excluded_job_titles: list[str]


@dataclass(frozen=True)
class RedrobSignals:
    recruiter_response_rate: float
    open_to_work: bool
    notice_period_days: int
    github_activity_score: float
    willing_to_relocate: bool
    profile_completeness: float
    last_active_days: int


@dataclass(frozen=True)
class CareerEntry:
    company: str
    title: str
    industry: str
    start_date: date
    end_date: Optional[date]
    description: str


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    name: str
    current_title: str
    years_of_experience: float
    skills: list[str]
    education: list[str]
    location: str
    industries: list[str]
    career_history: list[CareerEntry]
    redrob_signals: RedrobSignals
