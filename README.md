# 🚀 RedRank AI

> **Offline Intelligent Candidate Discovery Engine for the Redrob Data & AI Challenge**

RedRank AI is a high-performance, deterministic candidate ranking engine built specifically for the **Redrob Data & AI Challenge: Intelligent Candidate Discovery**.

Unlike traditional Applicant Tracking Systems (ATS) that primarily rely on keyword matching, RedRank AI evaluates candidates using a combination of **semantic profile understanding, behavioral hiring signals, integrity analysis, and deterministic weighted scoring** to identify the strongest candidates for a given job description.

The system is fully **offline**, **CPU-optimized**, **explainable**, and capable of processing **100,000+ candidate profiles** efficiently while satisfying the competition's execution constraints.

---

# ✨ Key Features

- 📄 Job Description Understanding
- 📂 Streaming JSONL Candidate Processing
- 🧠 Multi-Factor Candidate Evaluation
- 📊 Deterministic Weighted Scoring
- 📈 Behavioral Signal Integration
- 🛡 Candidate Integrity & Consistency Checks
- 💬 Explainable Candidate Reasoning
- ⚡ High-Performance Offline Processing
- 📁 Submission-Ready CSV Generation

---

# 🎯 Challenge Objective

The Redrob challenge requires building an intelligent ranking engine capable of:

- Understanding complex job descriptions
- Going beyond keyword matching
- Leveraging behavioral hiring signals
- Producing deterministic rankings
- Executing completely offline
- Running efficiently on CPU hardware

RedRank AI was designed specifically to satisfy these requirements.

---

# 🏗 System Architecture

```text
Job Description
        │
        ▼
Job Requirement Parser
        │
        ▼
Candidate JSONL Loader
        │
        ▼
Feature Engineering
        │
        ▼
Behavioral Signal Engine
        │
        ▼
Integrity Checker
        │
        ▼
Deterministic Scoring Engine
        │
        ▼
Ranking Engine
        │
        ▼
Reasoning Engine
        │
        ▼
submission.csv
```

---

# ⚙️ Candidate Evaluation Pipeline

Each candidate flows through the following stages:

1. Parse Job Description
2. Load Candidate Profile
3. Extract Structured Features
4. Analyze Behavioral Signals
5. Perform Integrity Checks
6. Calculate Deterministic Score
7. Rank Candidates
8. Generate Explainable Reasoning
9. Export Submission CSV

---

# 📊 Scoring Methodology

Candidate scores are computed using deterministic weighted scoring.

| Component | Weight |
|------------|--------|
| Skill Match | 35% |
| Experience Match | 20% |
| Career Relevance | 15% |
| Behavioral Signals | 15% |
| Integrity Score | 10% |
| Location Match | 3% |
| Education & Certifications | 2% |

The weights are fixed, reproducible, and ensure identical rankings for identical inputs.

---

# 📈 Behavioral Signals

The ranking engine incorporates recruiter-oriented behavioral indicators including:

- Recruiter Response Rate
- Open-to-Work Status
- Notice Period
- GitHub Activity
- Profile Completeness
- Last Active Date
- Willingness to Relocate

These signals help distinguish technically qualified but inactive candidates from highly engaged and available candidates.

---

# 🛡 Integrity Checks

To improve ranking reliability, RedRank AI validates candidate consistency through:

- Experience verification
- Career timeline validation
- Employment overlap detection
- Invalid date detection
- Duplicate employment detection
- Skill consistency verification
- Missing profile detection
- Behavioral consistency analysis

These checks reduce the impact of inconsistent or unrealistic candidate profiles.

---

# ⚡ Performance

Designed for large-scale recruitment datasets.

- ✅ Fully Offline
- ✅ CPU Only
- ✅ Streaming JSONL Processing
- ✅ Memory-Efficient Top-K Ranking
- ✅ Deterministic Output
- ✅ Explainable Results

During testing, the pipeline successfully processed approximately **100,000 candidate profiles** in **about one minute** on a standard desktop environment.

---

# 📂 Project Structure

```text
RedRank-AI/

├── data/
│   ├── candidate_schema.json
│   ├── job_description.docx
│   ├── redrob_signals_doc.docx
│   ├── submission_spec.docx
│   ├── sample_submission.csv
│   └── validate_submission.py
│
├── output/
│   └── submission.csv
│
├── src/
│   ├── loader.py
│   ├── feature_engineering.py
│   ├── signal_engine.py
│   ├── integrity_checker.py
│   ├── scoring_engine.py
│   ├── ranking_engine.py
│   ├── reasoning_engine.py
│   ├── submission_writer.py
│   ├── validator.py
│   └── pipeline.py
│
├── tests/
├── README.md
├── requirements.txt
├── run.py
├── LICENSE
└── .gitignore
```

---

# 🚀 Installation

```bash
pip install -r requirements.txt
```

---

# ▶️ Usage

Place the official challenge files inside the `data/` directory.

Run the pipeline:

```bash
python run.py
```

The generated submission will be available as:

```text
output/submission.csv
```

---

# 📄 Output Format

The generated CSV contains:

| Column |
|----------|
| candidate_id |
| rank |
| score |
| reasoning |

The format matches the official challenge submission specification.

---

# 🔒 Offline by Design

RedRank AI performs all candidate ranking locally.

- No external APIs
- No cloud inference
- No hosted LLMs
- No internet required during ranking

This ensures reproducible and deterministic evaluation.

---

# 🔮 Future Improvements

- Local embedding models (ONNX)
- Learning-to-Rank (LTR)
- Recruiter feedback integration
- Configurable scoring profiles
- Advanced skill ontology
- Multi-role optimization

---

# 📜 License

This project is licensed under the MIT License.

---

# 👨‍💻 Author

Developed as a Proof of Concept for the **Redrob Data & AI Challenge – Intelligent Candidate Discovery**.

If you found this project interesting, consider giving it a ⭐ on GitHub.
