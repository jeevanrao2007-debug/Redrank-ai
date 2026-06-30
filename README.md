# 🚀 RedRank AI

RedRank AI is an offline candidate ranking engine for the Redrob Data & AI Challenge: Intelligent Candidate Discovery.

The project is designed to read a job description, score a large candidate dataset deterministically, and generate a submission-ready CSV for evaluation. The implementation remains fully offline, CPU-based, and reproducible.

## Overview

RedRank AI combines structured profile analysis, behavioral signal interpretation, career consistency checks, and deterministic scoring to produce a ranked shortlist of candidates. It is intended for challenge-style evaluation where explainability, reproducibility, and offline execution are important.

## Architecture

The pipeline is organized into a small set of modules:

- Job description parsing
- Candidate loading from JSONL
- Feature engineering
- Signal analysis
- Integrity checks
- Deterministic scoring
- Ranking and reasoning
- CSV submission generation

## Features

- Offline processing with no external API dependency
- Streaming candidate ingestion from JSONL data
- Deterministic, explainable ranking logic
- Integrity and consistency checks
- Submission-ready CSV output
- Lightweight and reproducible execution

## Project Structure

```text
RedRank-AI/
├── data/
│   └── [official challenge files]
├── output/
│   └── submission.csv
├── src/
│   ├── feature_engineering.py
│   ├── integrity_checker.py
│   ├── loader.py
│   ├── models.py
│   ├── pipeline.py
│   ├── ranking_engine.py
│   ├── reasoning_engine.py
│   ├── scoring_engine.py
│   ├── signal_engine.py
│   ├── submission_writer.py
│   └── validator.py
├── tests/
├── LICENSE
├── README.md
├── requirements.txt
├── run.py
└── .gitignore
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

1. Place the official challenge files in the data/ directory.
2. Run the pipeline:

```bash
python run.py
```

3. The generated submission will be written to:

```text
output/submission.csv
```

## Scoring Methodology

The ranking logic uses deterministic weighted scoring across multiple factors, including skill alignment, experience fit, career relevance, behavioral signals, integrity, and location compatibility. The scoring is designed to be stable and reproducible for offline evaluation.

## Performance Summary

The implementation is optimized for large candidate datasets through streaming JSONL processing and memory-efficient top-k ranking. It runs entirely offline and does not require a GPU or external services.

## Output Format

The generated CSV contains the following columns:

- candidate_id
- rank
- score
- reasoning

## Future Improvements

Potential future enhancements include broader feature expansion, additional heuristics, and more detailed explainability support. This release focuses on a clean, reproducible, and professional public presentation of the existing solution.

## License

This project is licensed under the MIT License. See the LICENSE file for details.
