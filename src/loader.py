from __future__ import annotations

import logging
from datetime import date
from pathlib import Path
from typing import Generator

import orjson
import pandas as pd
from docx import Document

from src.exceptions import DataValidationError, DocumentReadError, InvalidSchemaError
from src.models import Candidate, CareerEntry, RedrobSignals

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_REQUIRED_RAW_CANDIDATE_FIELDS: frozenset[str] = frozenset(
    {
        "candidate_id",
        "profile",
        "career_history",
        "education",
        "skills",
        "redrob_signals",
    }
)

_REQUIRED_RAW_PROFILE_FIELDS: frozenset[str] = frozenset(
    {
        "anonymized_name",
        "location",
        "years_of_experience",
        "current_title",
        "current_industry",
    }
)

_REQUIRED_RAW_SIGNALS_FIELDS: frozenset[str] = frozenset(
    {
        "recruiter_response_rate",
        "open_to_work_flag",
        "notice_period_days",
        "github_activity_score",
        "willing_to_relocate",
        "profile_completeness_score",
        "last_active_date",
    }
)

_REQUIRED_CAREER_FIELDS: frozenset[str] = frozenset(
    {"company", "title", "industry", "start_date", "description"}
)


def _parse_date(value: str | None) -> date | None:
    """Parse an ISO-8601 date string into a date object, returning None on failure."""
    if value is None:
        return None
    try:
        return date.fromisoformat(value)
    except (ValueError, TypeError):
        return None


def _build_career_entry(raw: dict) -> CareerEntry | None:
    """Construct a CareerEntry from a raw dict, returning None if required fields are absent."""
    missing = _REQUIRED_CAREER_FIELDS - raw.keys()
    if missing:
        logger.warning("CareerEntry missing fields %s — skipping entry.", missing)
        return None

    start = _parse_date(raw.get("start_date"))
    if start is None:
        logger.warning("CareerEntry has unparseable start_date — skipping entry.")
        return None

    return CareerEntry(
        company=str(raw["company"]),
        title=str(raw["title"]),
        industry=str(raw["industry"]),
        start_date=start,
        end_date=_parse_date(raw.get("end_date")),
        description=str(raw.get("description", "")),
    )


def _build_redrob_signals(raw: dict) -> RedrobSignals | None:
    """Construct a RedrobSignals from a raw dict, returning None if required fields are absent."""
    missing = _REQUIRED_RAW_SIGNALS_FIELDS - raw.keys()
    if missing:
        logger.warning("RedrobSignals missing fields %s — skipping candidate.", missing)
        return None

    try:
        active_date = _parse_date(raw.get("last_active_date"))
        if active_date:
            last_active_days = max(0, (date.today() - active_date).days)
        else:
            last_active_days = 365

        # Normalize score bounds
        github = float(raw["github_activity_score"])
        github_normalized = max(0.0, github) / 100.0 if github >= 0 else 0.0
        profile_completeness = float(raw["profile_completeness_score"]) / 100.0

        return RedrobSignals(
            recruiter_response_rate=float(raw["recruiter_response_rate"]),
            open_to_work=bool(raw["open_to_work_flag"]),
            notice_period_days=int(raw["notice_period_days"]),
            github_activity_score=github_normalized,
            willing_to_relocate=bool(raw["willing_to_relocate"]),
            profile_completeness=profile_completeness,
            last_active_days=last_active_days,
        )
    except (ValueError, TypeError) as exc:
        logger.warning("RedrobSignals type coercion failed: %s — skipping candidate.", exc)
        return None


def _build_candidate(raw: dict) -> Candidate | None:
    """
    Validate and construct a Candidate from a raw dict.

    Returns None if required fields are missing or types are invalid;
    logs a warning and never raises.
    """
    missing = _REQUIRED_RAW_CANDIDATE_FIELDS - raw.keys()
    if missing:
        logger.warning(
            "Candidate record missing required root fields %s — skipping (candidate_id=%s).",
            missing,
            raw.get("candidate_id", "<unknown>"),
        )
        return None

    profile_raw = raw.get("profile")
    if not isinstance(profile_raw, dict):
        logger.warning(
            "candidate_id=%s has invalid or missing profile — skipping.",
            raw.get("candidate_id"),
        )
        return None

    missing_profile = _REQUIRED_RAW_PROFILE_FIELDS - profile_raw.keys()
    if missing_profile:
        logger.warning(
            "candidate_id=%s profile missing fields %s — skipping.",
            raw.get("candidate_id"),
            missing_profile,
        )
        return None

    signals_raw = raw.get("redrob_signals")
    if not isinstance(signals_raw, dict):
        logger.warning(
            "candidate_id=%s has invalid redrob_signals — skipping.",
            raw.get("candidate_id"),
        )
        return None

    signals = _build_redrob_signals(signals_raw)
    if signals is None:
        return None

    # Parse skills
    skills = []
    for s in raw.get("skills", []):
        if isinstance(s, dict) and "name" in s:
            skills.append(str(s["name"]))

    # Parse education
    education = []
    for e in raw.get("education", []):
        if isinstance(e, dict):
            deg = e.get("degree", "")
            fos = e.get("field_of_study", "")
            inst = e.get("institution", "")
            education.append(f"{deg} in {fos} from {inst}")

    # Parse industries
    ind_set = set()
    curr_ind = profile_raw.get("current_industry")
    if curr_ind:
        ind_set.add(str(curr_ind))
    for entry in raw.get("career_history", []):
        if isinstance(entry, dict) and "industry" in entry:
            ind_set.add(str(entry["industry"]))
    industries = list(ind_set)

    career_history: list[CareerEntry] = []
    for entry_raw in raw.get("career_history", []):
        if isinstance(entry_raw, dict):
            entry = _build_career_entry(entry_raw)
            if entry is not None:
                career_history.append(entry)

    try:
        return Candidate(
            candidate_id=str(raw["candidate_id"]),
            name=str(profile_raw["anonymized_name"]),
            current_title=str(profile_raw["current_title"]),
            years_of_experience=float(profile_raw["years_of_experience"]),
            skills=skills,
            education=education,
            location=str(profile_raw["location"]),
            industries=industries,
            career_history=career_history,
            redrob_signals=signals,
        )
    except (ValueError, TypeError) as exc:
        logger.warning(
            "Failed to construct Candidate (candidate_id=%s): %s — skipping.",
            raw.get("candidate_id"),
            exc,
        )
        return None



def _read_docx_text(path: Path) -> str:
    """Extract all paragraph text from a .docx file."""
    try:
        doc = Document(str(path))
        return "\n".join(para.text for para in doc.paragraphs)
    except Exception as exc:
        raise DocumentReadError(f"Cannot read document '{path}': {exc}") from exc


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_candidates(jsonl_path: str | Path) -> Generator[Candidate, None, None]:
    """
    Stream candidates one at a time from a JSONL file.

    Memory-efficient: never loads the entire file into memory.
    Skips and warns on malformed or incomplete records.

    Parameters
    ----------
    jsonl_path:
        Path to the candidates .jsonl file.

    Yields
    ------
    Candidate
        One fully validated Candidate per valid JSONL line.
    """
    path = Path(jsonl_path)
    if not path.is_file():
        raise FileNotFoundError(f"Candidates JSONL not found: {path}")

    with path.open("rb") as fh:
        for line_number, raw_line in enumerate(fh, start=1):
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                record: dict = orjson.loads(raw_line)
            except orjson.JSONDecodeError as exc:
                logger.warning("Line %d: JSON decode error — %s — skipping.", line_number, exc)
                continue

            candidate = _build_candidate(record)
            if candidate is not None:
                yield candidate


def load_sample_candidates(path: str | Path) -> list[Candidate]:
    """
    Load all candidates from a sample JSON file (array of objects).

    Parameters
    ----------
    path:
        Path to the sample_candidates.json file.

    Returns
    -------
    list[Candidate]
        All valid candidates parsed from the file.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Sample candidates file not found: {p}")

    try:
        raw_bytes = p.read_bytes()
        records = orjson.loads(raw_bytes)
    except orjson.JSONDecodeError as exc:
        raise DataValidationError(f"Cannot parse sample candidates JSON: {exc}") from exc

    if not isinstance(records, list):
        raise DataValidationError(
            f"Expected a JSON array in '{p}', got {type(records).__name__}."
        )

    candidates: list[Candidate] = []
    for record in records:
        if isinstance(record, dict):
            candidate = _build_candidate(record)
            if candidate is not None:
                candidates.append(candidate)

    return candidates


def load_candidate_schema(path: str | Path) -> dict:
    """
    Load and return the candidate JSON schema as a dict.

    Parameters
    ----------
    path:
        Path to the candidate_schema.json file.

    Returns
    -------
    dict
        The parsed JSON schema.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Candidate schema file not found: {p}")

    try:
        raw_bytes = p.read_bytes()
        schema = orjson.loads(raw_bytes)
    except orjson.JSONDecodeError as exc:
        raise InvalidSchemaError(f"Cannot parse candidate schema JSON: {exc}") from exc

    if not isinstance(schema, dict):
        raise InvalidSchemaError(
            f"Expected a JSON object in '{p}', got {type(schema).__name__}."
        )

    return schema


def load_job_description(path: str | Path) -> str:
    """
    Read and return the full text of the job description .docx.

    Parameters
    ----------
    path:
        Path to the job_description.docx file.

    Returns
    -------
    str
        All paragraph text joined by newlines.
    """
    return _read_docx_text(Path(path))


def load_redrob_signals_doc(path: str | Path) -> str:
    """
    Read and return the full text of the Redrob signals .docx.

    Parameters
    ----------
    path:
        Path to the redrob_signals_doc.docx file.

    Returns
    -------
    str
        All paragraph text joined by newlines.
    """
    return _read_docx_text(Path(path))


def load_submission_spec(path: str | Path) -> str:
    """
    Read and return the full text of the submission specification .docx.

    Parameters
    ----------
    path:
        Path to the submission_spec.docx file.

    Returns
    -------
    str
        All paragraph text joined by newlines.
    """
    return _read_docx_text(Path(path))


def load_sample_submission(path: str | Path) -> pd.DataFrame:
    """
    Load the sample submission CSV into a DataFrame.

    Parameters
    ----------
    path:
        Path to the sample_submission.csv file.

    Returns
    -------
    pandas.DataFrame
        The parsed submission data.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Sample submission file not found: {p}")

    try:
        return pd.read_csv(p)
    except Exception as exc:
        raise DataValidationError(f"Cannot read sample submission CSV '{p}': {exc}") from exc
