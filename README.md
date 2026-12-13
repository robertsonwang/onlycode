<img width="1438" height="364" alt="onlycode-wordmark" src="https://github.com/user-attachments/assets/ee64cc04-27c9-495c-a782-d69f200756eb" />

I built this local web app, with a lot of help from Claude, to prepare for technical interviews for senior research engineer, machine learning engineer, and data science roles. I reached late-stage interviews for all three role types and received three offers before accepting an L5 role at Google. This repository contains a mix of SQL, machine learning, model-interpretability, GPU, and LeetCode-style Python problems for timed interview practice. I hope it helps someone else down the line.

## Problem types

The app currently includes 58 problems spanning:

- **Python and data structures**: arrays and strings, hashing, dynamic programming, matrices, graphs, caching, and greedy algorithms. Examples include Two Sum, 3Sum, Coin Change, Word Search, and LRU Cache.
- **Machine learning from scratch**: implementation and debugging exercises for OLS, logistic and softmax regression, KNN, naive Bayes, K-means, decision trees, AdaBoost, neural networks, and sparse autoencoders.
- **Applied ML and AI systems**: RAG mini-pipelines, activation patching, residual-stream caching, probes and steering vectors, and LoRA shifts.
- **SQL and analytics**: campaign funnels, retention and reporting metrics, classifier and moderation analytics, time-series gaps and trends, set operations, cumulative shares, and policy or SLA calculations. SQL problems use DuckDB and Monaco's SQL editor.
- **GPU exercises**: Hugging Face activation patching and PyTorch activation streaming. These require a CUDA-capable NVIDIA host and the optional GPU dependencies.

Each problem has a difficulty label and an isolated test harness. Submissions receive per-case pass/fail results and execution time.

## Setup

### Prerequisites

- Python 3.11 or newer
- [`uv`](https://docs.astral.sh/uv/) for environment and dependency management
- A modern browser

### Quick start

From the repository root, install the default dependencies:

```bash
uv sync
```

Then start the API and open the app:

```bash
make init
```

`make init` starts Uvicorn on `http://127.0.0.1:8000`, waits briefly, and opens `frontend/index.html` in the default browser.

For a manual start, run:

```bash
cd backend
uv run uvicorn main:app --reload --port 8000
```

Keep that process running, then open `frontend/index.html` directly or serve the frontend with a static file server:

```bash
python3 -m http.server 3000 --directory frontend
```

Then visit `http://localhost:3000`. The browser-facing API remains at `http://127.0.0.1:8000`.

## Stack

- Backend: FastAPI and Uvicorn
- Database: SQLite for problem metadata and submission history
- SQL engine: DuckDB for SQL-mode problem harnesses
- Execution: isolated `python3 -c` subprocesses with timeouts and optional address-space limits
- Debugging: WebSocket/PTTY terminal runner with interactive Python debugging support
- Frontend: single-page HTML and JavaScript with Monaco Editor loaded from CDN
- ML dependencies: NumPy and scikit-learn; optional PyTorch and Hugging Face Transformers

## GPU exercises

Problem titles beginning with `[GPU]` require an NVIDIA CUDA GPU and fail explicitly when CUDA is unavailable. On the GPU host, install the optional dependencies:

```bash
uv sync --extra gpu
```

GPU submissions use longer runner timeouts and do not apply the generic virtual-memory limit, since CUDA can reserve large virtual address ranges.

## API

The backend exposes:

- `GET /problems`: sorted problem IDs, titles, and difficulty levels
- `GET /problems/{problem_id}`: problem markdown, starter code, editor language, title, and difficulty
- `POST /submit`: submit a Python solution or raw SQL query
- `WebSocket /ws/debug`: run a submission in an interactive terminal session
- Interactive documentation: `http://127.0.0.1:8000/docs`

Example submission:

```json
{
  "problem_id": "two_sum_variant",
  "code": "def solve(input_data):\n    return []"
}
```

SQL submissions send the raw query text as `code`; the backend automatically inserts it into the selected problem's Python/DuckDB harness.
