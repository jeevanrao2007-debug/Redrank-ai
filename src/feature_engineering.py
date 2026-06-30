from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Optional

from src.models import Candidate, CareerEntry, JobRequirements, RedrobSignals

# ---------------------------------------------------------------------------
# Module-level compiled constants — immutable, compiled once for performance
# ---------------------------------------------------------------------------

_RE_LEADERSHIP = re.compile(
    r"\b(lead|leader|head|director|vp|vice[\s\-]?president|manager|chief|"
    r"president|cto|ceo|coo|ciso|principal|architect)\b",
    re.IGNORECASE,
)

_RE_PHD = re.compile(r"\b(ph\.?d\.?|doctorate|doctoral)\b", re.IGNORECASE)
_RE_MASTERS = re.compile(
    r"\b(masters?|m\.?s\.?|m\.?eng\.?|mba|m\.?tech|m\.?sc\.?)\b", re.IGNORECASE
)
_RE_BACHELORS = re.compile(
    r"\b(bachelors?|b\.?s\.?|b\.?e\.?|b\.?tech|b\.?sc\.?|b\.?a\.?|undergraduate)\b",
    re.IGNORECASE,
)
_RE_ASSOCIATE = re.compile(r"\b(associates?|a\.?s\.?|a\.?a\.?)\b", re.IGNORECASE)
_RE_DIPLOMA = re.compile(
    r"\b(diploma|certificate|certification|certified|bootcamp)\b", re.IGNORECASE
)

# Seniority keyword → numeric level (higher = more senior)
_SENIORITY_MAP: tuple[tuple[tuple[str, ...], int], ...] = (
    (("ceo", "cto", "coo", "ciso", "chief", "president"), 7),
    (("vp", "vice president", "partner", "fellow"), 6),
    (("director", "principal"), 5),
    (("manager", "lead", "head", "staff"), 4),
    (("senior", "sr."), 3),
    (("junior", "jr.", "intern", "trainee"), 1),
)
_DEFAULT_SENIORITY: int = 2

# AI / ML skill vocabulary
_AI_SKILL_TOKENS: frozenset[str] = frozenset({
    "machine learning", "deep learning", "neural network", "artificial intelligence",
    "nlp", "natural language processing", "computer vision", "reinforcement learning",
    "transformers", "bert", "gpt", "llm", "large language model", "diffusion",
    "tensorflow", "pytorch", "keras", "scikit-learn", "sklearn", "xgboost",
    "lightgbm", "hugging face", "huggingface", "langchain", "llamaindex",
    "openai", "anthropic", "stable diffusion", "generative ai", "genai",
    "mlops", "ml ops", "fine-tuning", "finetuning", "prompt engineering",
    "model training", "feature engineering", "model serving",
})

# Vector database vocabulary
_VECTOR_DB_TOKENS: frozenset[str] = frozenset({
    "pinecone", "weaviate", "chroma", "chromadb", "milvus", "qdrant", "faiss",
    "pgvector", "vespa", "annoy", "scann",
    "vector database", "vector store", "vector search",
})

# Retrieval system vocabulary
_RETRIEVAL_TOKENS: frozenset[str] = frozenset({
    "retrieval augmented generation", "retrieval-augmented generation",
    "bm25", "tfidf", "tf-idf", "semantic search", "dense retrieval",
    "sparse retrieval", "hybrid search", "information retrieval",
    "document retrieval", "elasticsearch", "opensearch", "solr", "lucene",
    "rag",
})

# Embedding vocabulary
_EMBEDDING_TOKENS: frozenset[str] = frozenset({
    "embedding", "embeddings", "word2vec", "glove", "fasttext",
    "sentence transformers", "sentence-transformers", "openai embeddings",
    "text embeddings", "vector embeddings", "ada", "e5", "bge",
})

# Evaluation framework vocabulary
_EVAL_FRAMEWORK_TOKENS: frozenset[str] = frozenset({
    "mlflow", "wandb", "weights & biases", "neptune", "comet",
    "ragas", "deepeval", "trulens", "lm-eval", "helm", "eleuther",
    "model evaluation", "benchmarking",
})

# Certification keywords (multi-word preferred to reduce false positives)
_CERT_TOKENS: frozenset[str] = frozenset({
    "aws certified", "gcp certified", "google certified", "azure certified",
    "pmp certified", "cfa certified", "cissp", "cka", "ckad",
    "professional certificate", "certified professional", "certified developer",
    "certified engineer", "certified architect",
})

# Thresholds used in career calculations
_STABILITY_CAP_YEARS: float = 3.0       # average tenure capped at this for normalization
_SHORT_STINT_YEARS: float = 1.0         # tenure below this counts as job-hopping
_LEADERSHIP_ROLES_CAP: float = 3.0      # cap leadership count before normalizing


# ---------------------------------------------------------------------------
# FeatureVector dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureVector:
    """
    A structured, immutable representation of all measurable features
    derived from a single Candidate against a specific JobRequirements.

    Contains no scores, weights, or ranking logic.
    """

    # -- Skill features --
    skill_overlap_count: int
    required_skill_match_ratio: float
    preferred_skill_match_ratio: float
    missing_required_skills: tuple[str, ...]
    missing_preferred_skills: tuple[str, ...]

    # -- Experience features --
    years_experience: float
    experience_difference: float           # candidate exp - job midpoint; signed

    # -- Career trajectory features --
    career_relevance_score: float          # [0, 1]
    career_stability_score: float          # [0, 1]; avg tenure normalized
    job_hopping_score: float               # [0, 1]; fraction of short stints
    promotion_score: float                 # [0, 1]; seniority progression ratio
    leadership_score: float                # [0, 1]; leadership roles fraction

    # -- Industry & location --
    industry_match: float                  # [0, 1]; preferred industries matched
    location_match: bool

    # -- Behavioral signals (pass-through from RedrobSignals, already [0,1]) --
    github_activity_score: float
    recruiter_response_rate: float
    notice_period_days: int
    profile_completeness: float
    open_to_work: bool
    willing_to_relocate: bool
    last_active_days: int

    # -- Education & certifications --
    education_score: float                 # [0, 1]; highest detected degree level
    certification_score: float             # [0, 1]; normalized cert count

    # -- Integrity --
    integrity_score: float                 # [0, 1]; profile reliability proxy

    # -- AI / ML specific features --
    ai_skill_count: int
    vector_database_count: int
    retrieval_system_count: int
    embedding_experience: bool
    evaluation_framework_experience: bool


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _normalize(text: str) -> str:
    """Lowercase and strip a string for consistent comparisons."""
    return text.lower().strip()


def _normalize_skill_set(skills: list[str]) -> frozenset[str]:
    """Return a frozenset of normalized skills for O(1) lookup."""
    return frozenset(_normalize(s) for s in skills)


def _skill_matches(candidate_skill: str, required_skill: str) -> bool:
    """
    True if a normalized candidate skill covers a normalized required skill.

    Uses bidirectional substring containment to handle variants such as
    'python3' matching 'python' or 'ml (machine learning)' matching
    'machine learning'.
    """
    return (
        candidate_skill == required_skill
        or required_skill in candidate_skill
        or candidate_skill in required_skill
    )


def _count_token_matches(
    normalized_skills: frozenset[str],
    token_set: frozenset[str],
) -> int:
    """
    Count how many skills in *normalized_skills* match any token in *token_set*.

    Single-word tokens require an exact match to avoid false positives
    (e.g., 'rag' should not match 'storage').
    Multi-word tokens use substring containment.
    """
    count = 0
    for skill in normalized_skills:
        for token in token_set:
            if len(token.split()) > 1:
                # Multi-word: substring containment
                if token in skill or skill in token:
                    count += 1
                    break
            else:
                # Single-word: require exact equality
                if skill == token:
                    count += 1
                    break
    return count


def _has_token(
    normalized_skills: frozenset[str],
    token_set: frozenset[str],
) -> bool:
    """True if at least one skill matches any token in *token_set*."""
    for skill in normalized_skills:
        for token in token_set:
            if len(token.split()) > 1:
                if token in skill or skill in token:
                    return True
            else:
                if skill == token:
                    return True
    return False


def _assign_seniority(title: str) -> int:
    """Map a job title string to a numeric seniority level."""
    title_lower = _normalize(title)
    for keywords, level in _SENIORITY_MAP:
        if any(kw in title_lower for kw in keywords):
            return level
    return _DEFAULT_SENIORITY


def _compute_tenure_years(entry: CareerEntry, today: date) -> float:
    """Return the tenure of a career entry in fractional years (clamped to ≥ 0)."""
    end = entry.end_date if entry.end_date is not None else today
    days = max(0, (end - entry.start_date).days)
    return days / 365.25


def _education_level(entry: str) -> float:
    """Return a [0, 1] numeric level for a single education string."""
    if _RE_PHD.search(entry):
        return 1.0
    if _RE_MASTERS.search(entry):
        return 0.8
    if _RE_BACHELORS.search(entry):
        return 0.6
    if _RE_ASSOCIATE.search(entry):
        return 0.4
    if _RE_DIPLOMA.search(entry):
        return 0.2
    return 0.0


def _has_certification(entry: str) -> bool:
    """True if the entry string contains a known certification phrase."""
    entry_lower = _normalize(entry)
    return any(cert in entry_lower for cert in _CERT_TOKENS)


# ---------------------------------------------------------------------------
# Public helper functions — all pure (same input → same output, no side effects)
# ---------------------------------------------------------------------------


def extract_skill_features(
    candidate_skills: list[str],
    job_req: JobRequirements,
) -> dict:
    """
    Compute skill overlap metrics between candidate skills and job requirements.

    Returns a dict with keys:
        skill_overlap_count, required_skill_match_ratio,
        preferred_skill_match_ratio, missing_required_skills,
        missing_preferred_skills.
    """
    norm_candidate: frozenset[str] = _normalize_skill_set(candidate_skills)

    def _matched_by_any(required_skill: str) -> bool:
        req = _normalize(required_skill)
        return any(_skill_matches(cs, req) for cs in norm_candidate)

    matched_required = [s for s in job_req.required_skills if _matched_by_any(s)]
    missing_required = [s for s in job_req.required_skills if not _matched_by_any(s)]
    matched_preferred = [s for s in job_req.preferred_skills if _matched_by_any(s)]
    missing_preferred = [s for s in job_req.preferred_skills if not _matched_by_any(s)]

    n_required = len(job_req.required_skills)
    n_preferred = len(job_req.preferred_skills)

    return {
        "skill_overlap_count": len(matched_required),
        "required_skill_match_ratio": len(matched_required) / n_required if n_required else 0.0,
        "preferred_skill_match_ratio": len(matched_preferred) / n_preferred if n_preferred else 0.0,
        "missing_required_skills": tuple(missing_required),
        "missing_preferred_skills": tuple(missing_preferred),
    }


def extract_experience_features(
    candidate: Candidate,
    job_req: JobRequirements,
) -> dict:
    """
    Compute experience-related numeric features.

    Returns a dict with keys:
        years_experience, experience_difference.

    experience_difference is signed:
      negative  → below job midpoint
      zero      → exactly at midpoint
      positive  → above job midpoint
    """
    years: float = float(candidate.years_of_experience)
    midpoint: float = (job_req.minimum_experience + job_req.maximum_experience) / 2.0
    return {
        "years_experience": years,
        "experience_difference": round(years - midpoint, 4),
    }


def extract_location_features(
    candidate: Candidate,
    job_req: JobRequirements,
) -> dict:
    """
    Determine whether the candidate's location matches any preferred location.

    Uses bidirectional substring containment for partial city/country matches
    (e.g., 'Bangalore' matching 'Bangalore, India').

    Returns a dict with key:
        location_match.
    """
    if not job_req.preferred_locations:
        return {"location_match": False}

    candidate_loc: str = _normalize(candidate.location)
    preferred_normalized: frozenset[str] = frozenset(
        _normalize(loc) for loc in job_req.preferred_locations
    )

    location_match: bool = any(
        candidate_loc == pref or candidate_loc in pref or pref in candidate_loc
        for pref in preferred_normalized
    )

    return {"location_match": location_match}


def extract_industry_features(
    candidate: Candidate,
    job_req: JobRequirements,
) -> dict:
    """
    Compute the fraction of preferred industries represented in the candidate's history.

    Returns a dict with key:
        industry_match — [0, 1].
    """
    if not job_req.preferred_industries:
        return {"industry_match": 0.0}

    candidate_industries: frozenset[str] = frozenset(
        _normalize(ind) for ind in candidate.industries
    )
    preferred_normalized: list[str] = [
        _normalize(ind) for ind in job_req.preferred_industries
    ]

    matched: int = sum(
        1
        for pref in preferred_normalized
        if any(pref in cind or cind in pref for cind in candidate_industries)
    )

    return {"industry_match": matched / len(job_req.preferred_industries)}


def extract_behavior_features(signals: RedrobSignals) -> dict:
    """
    Pass through all behavioral signals from RedrobSignals unchanged.

    Values are already normalized ([0, 1] for rates, bool for flags, int for days).

    Returns a dict with keys:
        github_activity_score, recruiter_response_rate, notice_period_days,
        profile_completeness, open_to_work, willing_to_relocate, last_active_days.
    """
    return {
        "github_activity_score": signals.github_activity_score,
        "recruiter_response_rate": signals.recruiter_response_rate,
        "notice_period_days": signals.notice_period_days,
        "profile_completeness": signals.profile_completeness,
        "open_to_work": signals.open_to_work,
        "willing_to_relocate": signals.willing_to_relocate,
        "last_active_days": signals.last_active_days,
    }


def extract_career_features(
    career_history: list[CareerEntry],
    job_req: JobRequirements,
) -> dict:
    """
    Derive measurable career trajectory features from the candidate's career history.

    Returns a dict with keys:
        career_relevance_score, career_stability_score, job_hopping_score,
        promotion_score, leadership_score.

    All scores are [0, 1].
    Empty career history returns all zeros except promotion_score = 0.0.
    """
    if not career_history:
        return {
            "career_relevance_score": 0.0,
            "career_stability_score": 0.0,
            "job_hopping_score": 0.0,
            "promotion_score": 0.0,
            "leadership_score": 0.0,
        }

    today: date = date.today()
    n: int = len(career_history)

    # --- Tenure analysis ---
    tenures: list[float] = [_compute_tenure_years(e, today) for e in career_history]
    avg_tenure: float = sum(tenures) / n
    short_stints: int = sum(1 for t in tenures if t < _SHORT_STINT_YEARS)

    career_stability_score: float = min(avg_tenure / _STABILITY_CAP_YEARS, 1.0)
    job_hopping_score: float = short_stints / n

    # --- Promotion / seniority progression ---
    sorted_entries: list[CareerEntry] = sorted(career_history, key=lambda e: e.start_date)
    seniority_levels: list[int] = [_assign_seniority(e.title) for e in sorted_entries]

    if n > 1:
        non_regressions: int = sum(
            1
            for i in range(n - 1)
            if seniority_levels[i + 1] >= seniority_levels[i]
        )
        promotion_score: float = non_regressions / (n - 1)
    else:
        promotion_score = 1.0  # single role — no regression possible

    # --- Leadership presence ---
    leadership_roles: int = sum(
        1
        for e in career_history
        if _RE_LEADERSHIP.search(e.title) or _RE_LEADERSHIP.search(e.description)
    )
    leadership_score: float = min(leadership_roles / _LEADERSHIP_ROLES_CAP, 1.0)

    # --- Career relevance to target role ---
    role_words: frozenset[str] = frozenset(
        w for w in job_req.role.lower().split() if len(w) > 2
    )
    preferred_title_words: frozenset[str] = frozenset(
        w
        for pt in job_req.preferred_job_titles
        for w in _normalize(pt).split()
        if len(w) > 2
    )
    relevant_words: frozenset[str] = role_words | preferred_title_words

    relevant_entries: int = sum(
        1
        for e in career_history
        if any(word in _normalize(e.title) for word in relevant_words)
    )
    career_relevance_score: float = relevant_entries / n if relevant_words else 0.0

    return {
        "career_relevance_score": career_relevance_score,
        "career_stability_score": career_stability_score,
        "job_hopping_score": job_hopping_score,
        "promotion_score": promotion_score,
        "leadership_score": leadership_score,
    }


def extract_education_features(
    education: list[str],
    skills: list[str],
) -> dict:
    """
    Determine the highest education level and count certifications.

    education_score is the highest degree level detected across all entries ([0, 1]).
    certification_score is the normalized count of certification phrases found
    in education + skills combined (capped at 3 = 1.0).

    Returns a dict with keys:
        education_score, certification_score.
    """
    education_score: float = max(
        (_education_level(entry) for entry in education),
        default=0.0,
    )

    all_entries: list[str] = education + skills
    cert_count: int = sum(1 for entry in all_entries if _has_certification(entry))
    certification_score: float = min(cert_count / 3.0, 1.0)

    return {
        "education_score": education_score,
        "certification_score": certification_score,
    }


def extract_integrity_features(signals: RedrobSignals) -> dict:
    """
    Compute a data-integrity proxy for the candidate record.

    Uses profile_completeness and recruiter_response_rate as signals of
    how reliable and trustworthy the candidate's data is.

    Returns a dict with key:
        integrity_score — [0, 1].
    """
    integrity_score: float = (
        signals.profile_completeness + signals.recruiter_response_rate
    ) / 2.0

    return {"integrity_score": integrity_score}


def extract_ai_features(
    candidate_skills: list[str],
    career_history: list[CareerEntry],
) -> dict:
    """
    Detect AI/ML-specific technology experience from skills and career descriptions.

    Returns a dict with keys:
        ai_skill_count, vector_database_count, retrieval_system_count,
        embedding_experience, evaluation_framework_experience.
    """
    norm_skills: frozenset[str] = _normalize_skill_set(candidate_skills)

    # Augment with single normalized tokens from career descriptions
    description_tokens: frozenset[str] = frozenset(
        token
        for entry in career_history
        for token in _normalize(entry.description).split()
        if len(token) > 2
    )
    combined: frozenset[str] = norm_skills | description_tokens

    return {
        "ai_skill_count": _count_token_matches(norm_skills, _AI_SKILL_TOKENS),
        "vector_database_count": _count_token_matches(norm_skills, _VECTOR_DB_TOKENS),
        "retrieval_system_count": _count_token_matches(norm_skills, _RETRIEVAL_TOKENS),
        "embedding_experience": _has_token(combined, _EMBEDDING_TOKENS),
        "evaluation_framework_experience": _has_token(combined, _EVAL_FRAMEWORK_TOKENS),
    }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def build_feature_vector(
    candidate: Candidate,
    job_req: JobRequirements,
) -> FeatureVector:
    """
    Transform a Candidate and JobRequirements into a FeatureVector.

    This is the only public entry point for the feature engineering layer.
    All computation is delegated to pure helper functions.
    Returns a single immutable FeatureVector. No scores, weights, or ranking.

    Parameters
    ----------
    candidate:
        A fully constructed Candidate object.
    job_req:
        The JobRequirements to evaluate the candidate against.

    Returns
    -------
    FeatureVector
        All measurable features derived from the candidate and job requirements.
    """
    return FeatureVector(
        **extract_skill_features(candidate.skills, job_req),
        **extract_experience_features(candidate, job_req),
        **extract_location_features(candidate, job_req),
        **extract_industry_features(candidate, job_req),
        **extract_behavior_features(candidate.redrob_signals),
        **extract_career_features(candidate.career_history, job_req),
        **extract_education_features(candidate.education, candidate.skills),
        **extract_integrity_features(candidate.redrob_signals),
        **extract_ai_features(candidate.skills, candidate.career_history),
    )
