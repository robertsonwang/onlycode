<img width="1438" height="364" alt="onlycode-wordmark" src="https://github.com/user-attachments/assets/ee64cc04-27c9-495c-a782-d69f200756eb" />

I spun up this local web app, with a lot of help from Claude, to prepare for technical interviews for senior research engineer, machine learning engineer, and data science roles. I ended up getting to late stage interviews for all 3 roles and 2 offers. This repo contains problems spanning SQL, ML algorithms, and easy to medium difficulty LeetCode-style Python problems. Hope this helps someone else down the line!

## Stack

- Backend: FastAPI
- Database: SQLite
- Execution: subprocess + resource limits (`resource.setrlimit`)
- Frontend: single-page HTML + JS + Monaco Editor (CDN)

## Setup with uv

1. Create/update the environment and install dependencies:

   uv sync

2. Start backend API:

   cd backend
   uv run uvicorn main:app --reload --port 8000

3. Open frontend in browser:

   Open `frontend/index.html` directly, or run a static file server and open it.

## GPU exercises

Problems whose titles begin with `[GPU]` require an NVIDIA CUDA GPU and fail
explicitly when CUDA is unavailable. On the GPU host, install their optional
PyTorch and Hugging Face dependencies before starting the backend:

   uv sync --extra gpu

The GPU problems use a longer per-submission timeout and disable the generic
virtual-memory limit because CUDA reserves large virtual address ranges.

## API

- GET /problems
- GET /problems/{id}
- POST /submit with JSON body:

  {
    "problem_id": "two_sum_variant",
    "code": "def solve(input_data):\n    return []"
  }
