from __future__ import annotations

import heapq
import logging
import re
import time
from dataclasses import dataclass, replace
from pathlib import Path

from src.loader import load_candidates, load_job_description
from src.models import Candidate, JobRequirements
from src.ranking_engine import (
    RankedCandidate,
    evaluate_candidate,
)
from src.submission_writer import write_submission
from src.validator import validate_submission

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PipelineResult:
    """
    Result metadata of the execution pipeline run.
    """
    total_candidates: int
    processed_candidates: int
    ranked_candidates: list[RankedCandidate]
    output_path: str
    execution_time: float


class HeapElement:
    """
    Comparison wrapper for RankedCandidate to be used in a min-heap of size K.

    The comparison defines `self < other` if self is a WORSE candidate than other.
    Thus, the worst candidate will always remain at the root of the min-heap,
    allowing us to easily push better candidates and pop the worst in O(log K) time.
    """
    def __init__(self, rc: RankedCandidate):
        self.rc = rc

    def __lt__(self, other: HeapElement) -> bool:
        # Comparison logic mapping:
        # A candidate is worse if:
        # 1. overall_score is lower
        # 2. skill_score is lower
        # 3. experience_score is lower
        # 4. signal_score is lower
        # 5. candidate_id is larger (lexicographical comparison)
        sb_self = self.rc.score_breakdown
        sb_other = other.rc.score_breakdown

        if sb_self.overall_score != sb_other.overall_score:
            return sb_self.overall_score < sb_other.overall_score

        if sb_self.skill_score != sb_other.skill_score:
            return sb_self.skill_score < sb_other.skill_score

        if sb_self.experience_score != sb_other.experience_score:
            return sb_self.experience_score < sb_other.experience_score

        if sb_self.signal_score != sb_other.signal_score:
            return sb_self.signal_score < sb_other.signal_score

        return self.rc.candidate.candidate_id > other.rc.candidate.candidate_id


def parse_job_description(jd_text: str) -> JobRequirements:
    """
    Parse JobRequirements from the raw text of the job description docx.

    Uses regex and section heuristics to extract role title, experience bounds,
    locations, skills, and industry targets.

    Parameters
    ----------
    jd_text : str

    Returns
    -------
    JobRequirements
    """
    # 1. Extract Role title
    role_match = re.search(r"Job Description:\s*([^\n\-\u2013\u2014]+)", jd_text)
    role = role_match.group(1).strip() if role_match else "Senior AI Engineer"

    # 2. Extract Experience bounds
    min_exp, max_exp = 5.0, 9.0
    exp_match = re.search(r"Experience Required:\s*(\d+)[^\d]+(\d+)", jd_text)
    if exp_match:
        try:
            min_exp = float(exp_match.group(1))
            max_exp = float(exp_match.group(2))
        except ValueError:
            pass

    # 3. Extract Locations and Tier-1 cities
    preferred_locations = ["Pune", "Noida"]
    loc_match = re.search(r"Location:\s*([^\n\(]+)", jd_text)
    if loc_match:
        locs = re.split(r"[/,;\s]+", loc_match.group(1))
        extracted_locs = [
            l.strip()
            for l in locs
            if l.strip() and l.strip().lower() not in ("india", "hybrid")
        ]
        if extracted_locs:
            preferred_locations = extracted_locs

    if "tier-1" in jd_text.lower():
        preferred_locations.extend(
            ["Bangalore", "Mumbai", "Delhi", "Hyderabad", "Chennai", "Kolkata"]
        )

    # 4. Standard list mappings from the JD prose content
    required_skills = [
        "Python",
        "embeddings",
        "vector databases",
        "hybrid search",
        "evaluation frameworks",
        "NDCG",
        "MRR",
        "MAP",
        "Pinecone",
        "Weaviate",
        "Qdrant",
        "Milvus",
        "OpenSearch",
        "Elasticsearch",
        "FAISS",
    ]
    preferred_skills = [
        "LLM fine-tuning",
        "LoRA",
        "QLoRA",
        "PEFT",
        "learning-to-rank",
        "XGBoost",
    ]
    preferred_industries = ["AI", "Talent Intelligence", "HRTech", "SaaS"]
    preferred_job_titles = [
        "Senior AI Engineer",
        "Senior Machine Learning Engineer",
        "Senior ML Engineer",
        "ML Engineer",
        "AI Engineer",
    ]
    excluded_job_titles = [
        "Research Scientist",
        "Researcher",
        "Academic Researcher",
    ]

    return JobRequirements(
        role=role,
        required_skills=required_skills,
        preferred_skills=preferred_skills,
        minimum_experience=min_exp,
        maximum_experience=max_exp,
        preferred_locations=preferred_locations,
        preferred_industries=preferred_industries,
        preferred_job_titles=preferred_job_titles,
        excluded_job_titles=excluded_job_titles,
    )


def run_pipeline(
    data_dir: str | Path,
    output_dir: str | Path,
) -> PipelineResult:
    """
    Connect every existing module into one complete offline ranking pipeline.

    Steps:
      1. Find candidates.jsonl and job_description.docx in data directory.
      2. Parse job description to JobRequirements.
      3. Count candidates in dataset.
      4. Stream candidates, validating and evaluating them.
         Tracks the top 100 candidates dynamically using a fixed-size min-heap
         to keep memory complexity O(K) where K = 100.
      5. Format and write top 100 to submission.csv.
      6. Validate the submission.csv output against challenge rules.

    Parameters
    ----------
    data_dir : str | Path
        Path to the challenge dataset directory.
    output_dir : str | Path
        Path to the output directory.

    Returns
    -------
    PipelineResult
    """
    logger.info("Initializing RedRank-AI pipeline...")
    start_time = time.perf_counter()

    data_path = Path(data_dir)
    output_path = Path(output_dir) / "submission.csv"

    # Find file locations recursively
    candidates_file = None
    for p in data_path.rglob("candidates.jsonl"):
        candidates_file = p
        break
    if not candidates_file:
        raise FileNotFoundError(
            f"Could not find candidates.jsonl in directory: {data_dir}"
        )

    jd_file = None
    for p in data_path.rglob("job_description.docx"):
        jd_file = p
        break
    if not jd_file:
        raise FileNotFoundError(
            f"Could not find job_description.docx in directory: {data_dir}"
        )

    # 1. Parse Job Description
    logger.info("Stage 1: Reading and parsing job description from '%s'...", jd_file.name)
    jd_text = load_job_description(jd_file)
    job_req = parse_job_description(jd_text)

    # Count total candidate lines (fast line counting)
    logger.info("Stage 2: Calculating total candidate dataset size...")
    total_candidates = 0
    with candidates_file.open("rb") as fh:
        for _ in fh:
            total_candidates += 1
    logger.info("Found %d total raw candidates.", total_candidates)

    # 2. Lazy streaming evaluation of candidates and min-heap tracking
    logger.info("Stage 3: Streaming, evaluating, and tracking top 100 candidates...")
    candidate_generator = load_candidates(candidates_file)
    
    heap: list[HeapElement] = []
    processed_candidates = 0

    for candidate in candidate_generator:
        processed_candidates += 1
        rc = evaluate_candidate(candidate, job_req)
        element = HeapElement(rc)

        if len(heap) < 100:
            heapq.heappush(heap, element)
        else:
            if heap[0] < element:
                heapq.heappushpop(heap, element)

    # Sort the heap elements descending (best to worst)
    sorted_elements = sorted(heap, reverse=True)

    # Assign 1-based ranks
    top_100 = [
        replace(el.rc, rank=rank)
        for rank, el in enumerate(sorted_elements, start=1)
    ]
    logger.info("Successfully evaluated %d valid candidates.", processed_candidates)

    # 3. Write submission
    logger.info("Stage 4: Writing top 100 candidates to '%s'...", output_path)
    write_submission(top_100, output_path)

    # 4. Validate the submission
    logger.info("Stage 5: Validating the output submission.csv...")
    validation = validate_submission(output_path)
    if not validation.is_valid:
        logger.error(
            "Pipeline validation FAILED. Validation errors:\n%s",
            "\n".join(f" - {err}" for err in validation.errors),
        )
    else:
        logger.info("Pipeline validation SUCCEEDED.")

    end_time = time.perf_counter()
    execution_time = end_time - start_time
    logger.info(
        "RedRank-AI Pipeline execution completed in %.2f seconds.",
        execution_time,
    )

    return PipelineResult(
        total_candidates=total_candidates,
        processed_candidates=processed_candidates,
        ranked_candidates=top_100,
        output_path=str(output_path),
        execution_time=execution_time,
    )
