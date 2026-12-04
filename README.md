# P&ID Visual Task Factory

> **Innodata Track 2** — A production-grade, modular full-stack platform for deterministic procedural P&ID schematic generation, four visual reasoning task families, mutation-based validation, and vision-vs-blind VLM benchmarking.

[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com)
[![Docker](https://img.shields.io/badge/docker-ready-2496ED.svg)](https://docker.com)
[![Tests](https://img.shields.io/badge/tests-58%20passing-brightgreen.svg)](#testing)

---

## 🎯 Overview

The **Visual Task Factory** generates industrial Piping & Instrumentation Diagrams (P&IDs) *procedurally* (no diffusion models), compiles four visual reasoning task types per world, validates every task through deterministic mutation testing, and benchmarks Vision Language Models in both **vision** (image + text) and **blind** (text-only) modes.

### Task Types

| Task Type | Description | Ground Truth |
|-----------|-------------|--------------|
| `flow_reachability` | Is there an open fluid path from pump P-*X* to tank T-*Y*? | YES / NO |
| `fault_isolation` | Which single closed valve blocks flow from pump P-*X* to tank T-*Y*? | Valve ID (V-*) |
| `conditional_counting` | How many open valves are incident on junction J-*X*? | Integer |
| `compliance_check` | Which sensor violates its operating range? | Sensor ID (S-*) |

### Visual Tiers

| Tier | Description | Use Case |
|------|-------------|----------|
| `clean` | Vector-sharp, minimal annotations | Upper-bound vision capability |
| `cluttered` | Added dimension lines, weld dots, tag clouds | Realistic drawing density |
| `degraded_scan` | Rotation ±1°, Gaussian noise, halftone, vignette, fax artifacts | Legacy scan robustness |

---

## 🏗 Architecture

```
pid_factory/
├── core/               # Config, JSON logging (request_id, duration_ms), domain exceptions
├── schemas/            # Pydantic v2 models: WorldState, TaskRecord, Evaluation, Validation
├── services/
│   ├── semantics.py    # NetworkX solvers + mutation search (single source of truth)
│   ├── layout.py       # Fixed topology with seeded jitter / ID shuffle
│   ├── renderer.py     # Pillow rendering (3 tiers, deterministic PNG)
│   ├── generator_service.py  # Batch generation + self-verification (24 retries max)
│   ├── validator_service.py  # Symbolic + SHA-256 + pixel-delta + stale-answer audit
│   ├── grading.py      # Strict FINAL ANSWER parsing, LLM-free grading
│   ├── evaluator_service.py  # Async orchestration, retries, timeouts, provider DI
│   └── providers/      # Gemini, OpenRouter, OpenAI, Offline simulator
├── api/                # Thin routers, DI container, middleware (CSP, request IDs)
├── cli/                # Typer-like argparse commands: generate, validate, evaluate, all
├── static/             # Self-contained Web Studio (vanilla JS, custom CSS, no CDN)
└── tests/              # 58 tests: semantics, determinism, mutation, grading, API, storage
```

### Non-Negotiables (Enforced)

- ✅ **CPU offload** — `asyncio.to_thread` for all Pillow/NetworkX work
- ✅ **Secrets hygiene** — `.env` or `X-Provider-Api-Key` header, never logged
- ✅ **Non-root Docker** — `appuser` (UID 10001), `HEALTHCHECK` via `/healthz`
- ✅ **No LLM-as-judge** — Deterministic regex/symbolic grading only
- ✅ **Mutation proof** — `sha256_before != sha256_after` AND stale answer invalidated
- ✅ **Blind baseline** — Text-only mode with identical prompt structure

---

## 🚀 Quick Start

### Prerequisites

- Python 3.11+ (3.14 works locally; Docker targets 3.11-slim)
- Docker 24+ (for containerized deployment)

### Local Development

```bash
# Clone / navigate
cd gemini_track2

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate  # Linux/macOS

# Install dependencies
pip install -r requirements.txt -r requirements-dev.txt

# Run API server (dev)
python app.py
# → http://127.0.0.1:8000  (Web Studio)
# → http://127.0.0.1:8000/docs  (OpenAPI)

# Run tests
python -m pytest -q
```

### Headless CLI Pipeline

```bash
# Full pipeline: generate → validate → evaluate (blind + vision) → reports
python run_pipeline.py --artifact-root outputs all \
  --worlds 6 --difficulty mixed --seed 2026 \
  --providers offline --modes both --fail-on-validation

# Outputs written to outputs/:
#   images/           # 6 P&ID PNGs (1600×1000)
#   mutants/          # 30 mutated images (one per task)
#   tasks/            # 30 TaskRecord JSONs
#   validations/      # 30 ValidationReport JSONs
#   evaluations/      # 2 EvaluationBatch JSONs
#   reports/          # benchmark_report.json, latest_failures.csv
```

### Docker (Production)

```bash
# Build
docker build -t pid-visual-task-factory:1.0.0 .

# Run (detached)
docker run -d \
  --name pid-factory \
  -p 8000:8000 \
  -e GEMINI_API_KEY=... \
  -e OPENROUTER_API_KEY=... \
  -e OPENAI_API_KEY=... \
  -v $(pwd)/outputs:/app/outputs \
  pid-visual-task-factory:1.0.0

# Verify
curl http://127.0.0.1:8000/healthz
# {"status":"ok","service":"P&ID Visual Task Factory","version":"1.0.0",...}
```

---

## 🖥 Web Studio (4 Tabs)

| Tab | Purpose | Key Features |
|-----|---------|--------------|
| **01 Task Factory** | Generate & browse tasks | Paginated gallery, filters, task detail modal with zoomable schematic |
| **02 Validation & Mutation Lab** | Audit any task | Single-valve flip, SHA-256 diff, pixel delta, stale-answer rejection, history |
| **03 Live VLM Arena** | Benchmark providers | Vision vs blind modes, scope selection (batch/all/manual), donut accuracy, breakdown bars |
| **04 Findings & Failures** | Post-hoc analysis | KPI cards, auto insights (vision-vs-blind gap, difficulty frontier, dominant failure), CSV export |

![Web Studio](static/favicon.svg)

---

## 📡 REST API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/healthz` | Liveness probe |
| `GET` | `/readyz` | Readiness probe |
| `GET` | `/api/providers` | List providers + availability |
| `POST` | `/api/generate` | Create new batch (worlds, difficulty, seed, task_types) |
| `GET` | `/api/tasks` | Paginated task list (filters: difficulty, task_type) |
| `GET` | `/api/tasks/{task_id}` | Full task detail + ground truth |
| `GET` | `/api/worlds` | List generated worlds |
| `GET` | `/api/worlds/{world_id}` | WorldState + valve states |
| `POST` | `/api/validate` | Run mutation audit on a task |
| `GET` | `/api/validations` | Paginated validation history |
| `GET` | `/api/validations/{task_id}` | Fetch stored validation report |
| `POST` | `/api/evaluate` | Run evaluation batch (task_ids, provider, mode, model?, key header) |
| `GET` | `/api/results` | Paginated evaluation results (filters: provider, mode, difficulty, task_type) |
| `GET` | `/api/evaluations` | List evaluation batches |

### Example: Generate → Validate → Evaluate

```bash
# Generate
curl -X POST http://127.0.0.1:8000/api/generate \
  -H "Content-Type: application/json" \
  -d '{"worlds": 1, "difficulty": "clean", "seed": 42, "task_types": ["flow_reachability", "fault_isolation", "conditional_counting", "compliance_check"]}'

# Validate (mutation test)
curl -X POST http://127.0.0.1:8000/api/validate \
  -H "Content-Type: application/json" \
  -d '{"task_id": "task_..."}'

# Evaluate (offline simulator, vision mode)
curl -X POST http://127.0.0.1:8000/api/evaluate \
  -H "Content-Type: application/json" \
  -d '{"task_ids": ["task_..."], "provider": "offline", "mode": "vision"}'
```

---

## 🧪 Testing

```bash
# Full test suite (58 tests)
python -m pytest -q

# With coverage
python -m pytest --cov=pid_factory --cov-report=term-missing

# Specific modules
python -m pytest tests/test_semantics.py -v
python -m pytest tests/test_api.py -v
```

### Test Coverage Areas

| Module | Focus |
|--------|-------|
| `test_semantics.py` | NetworkX solvers, dominator logic, counting, compliance, mutation existence |
| `test_generation.py` | Seed determinism, task compilation, tier rotation, render invariants |
| `test_grading.py` | FINAL ANSWER parsing, strict extraction, type-specific errors, blind prompts |
| `test_validation.py` | 9 mutation checks, tamper detection (hash, answer, missing image, world mismatch) |
| `test_artifact_store.py` | Atomic writes, JSONL append, path traversal rejection, repository filters |
| `test_renderer.py` | Byte determinism, tier pixel differences, colour richness |
| `test_api.py` | Full HTTP contract: generate → tasks → validate → evaluate → results |

---

## 📊 Benchmark Results (Offline Simulator, 6 worlds / 30 tasks)

| Mode | Accuracy | Clean | Cluttered | Degraded |
|------|----------|-------|-----------|----------|
| **Vision** | **70%** | 80% | 80% | 50% |
| **Blind** | **30%** | 50% | 10% | 30% |
| **Gap** | **+40pp** | +30pp | **+70pp** | +20pp |

> The vision channel provides substantial gains on `clean` and `cluttered` tiers; `degraded_scan` noise narrows the gap, confirming visual reasoning degrades gracefully.

### Failure Taxonomy (Blind Mode)

| Category | Count | Description |
|----------|-------|-------------|
| `path_tracing_error` | 6 | Multi-hop reachability without visual access |
| `fault_isolation_error` | 3 | Valve identification from topology alone |
| `counting_error` / `off_by_one_count` | 4 | Incident-edge counting without visual grouping |
| `compliance_mismatch` | 3 | Instrument mapping without visual context |

---

## 🔧 Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `APP_ENV` | `development` | `production` enables JSON logging |
| `ARTIFACT_ROOT` | `./outputs` | Persistent artifact directory |
| `STATIC_DIR` | `./static` | Web Studio assets |
| `HOST` / `PORT` | `0.0.0.0:8000` | Server bind |
| `LOG_JSON` | `false` | Structured JSON logs |
| `LOG_LEVEL` | `INFO` | Log verbosity |
| `OFFLINE_LATENCY_MS` | `50` | Simulated provider latency |
| `MAX_EVAL_TASKS` | `100` | Server-side evaluation cap |
| `EVAL_TIMEOUT_S` | `120` | Per-request timeout |
| `GEMINI_API_KEY` | — | Google Gemini key |
| `OPENROUTER_API_KEY` | — | OpenRouter key |
| `OPENAI_API_KEY` | — | OpenAI / compatible key |

Keys can also be supplied per-request via `X-Provider-Api-Key` header (session-only, never logged).

---

## 🐳 Docker Details

```dockerfile
# Multi-stage not needed — single runtime image
FROM python:3.11-slim
# fonts-dejavu-core for renderer fallback
RUN apt-get update && apt-get install -y --no-install-recommends fonts-dejavu-core && rm -rf /var/lib/apt/lists/*
# Non-root user
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin appuser
# HEALTHCHECK via urllib to /healthz
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4).getcode() == 200 else 1)"
USER appuser
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--no-server-header"]
```

### Build & Run

```bash
docker build -t pid-visual-task-factory:1.0.0 .
docker run -d --name pid-factory -p 8000:8000 \
  -e GEMINI_API_KEY=... \
  -v $(pwd)/outputs:/app/outputs \
  pid-visual-task-factory:1.0.0

# Verify health
docker exec pid-factory id
# uid=10001(appuser) gid=10001(appuser)
docker inspect --format '{{.State.Health.Status}}' pid-factory
# healthy
```

---

## 📁 Artifact Structure

```
outputs/
├── images/
│   └── {world_id}.png              # 1600×1000 PNG per world
├── mutants/
│   └── {task_id}_{valve}_{state}.png   # Mutated schematic per task
├── tasks/
│   └── {task_id}.json              # TaskRecord (with ground_truth)
├── worlds/
│   └── {world_id}.json             # WorldState (topology + valve states)
├── validations/
│   └── {validation_id}.json        # ValidationReport (9 checks + mutation)
├── evaluations/
│   └── {evaluation_batch_id}.json  # EvaluateResponse (summary + results)
└── reports/
    ├── benchmark_{timestamp}.json   # Full pipeline report
    ├── benchmark_report.json        # Latest symlink target
    ├── failures_{timestamp}.csv     # Per-response failure ledger
    └── latest_failures.csv          # Latest symlink target
```

---

## 🎨 Visual Encoding (Legend)

| Symbol | Meaning |
|--------|---------|
| 🟢 Green bow-tie + center dot | Valve **OPEN** |
| 🔴 Red bow-tie + perpendicular bar | Valve **CLOSED** |
| ⚫ Dark dot | Junction |
| 🔵 Blue circle | Pump (P-*) |
| 🟤 Amber cylinder | Tank (T-*) |
| 🟣 Purple bubble + dashed leader | Sensor (S-*) |
| ⚪ Crossing without dot | **Not connected** |

---

## 📈 Design Decisions

| Decision | Rationale |
|----------|-----------|
| **Fixed topology + seeded jitter** | Reproducible benchmarks; no stochastic drift |
| **One image per world** | Shared context across 5 tasks; realistic multi-task setting |
| **Immediate dominators for fault isolation** | Graph-theoretic "single point of failure" = correct valve |
| **Mutation = single valve flip** | Minimal intervention; proves answer sensitivity |
| **Blind mode = text-only prompt** | Identical prompt structure, image suppressed |
| **Offline simulator** | CI/CD friendly; deterministic "model" for smoke tests |
| **Vanilla JS + custom CSS** | Offline Docker reliability; no CDN, no build step |

---

## 🤝 Contributing

```bash
# Lint + format
python -m ruff check .
python -m ruff format .

# Type check (optional)
python -m mypy pid_factory

# Tests
python -m pytest -q
```

---

## 📄 License

Proprietary — Innodata Track 2 deliverable.

---

## 📚 References

- `TECHNICAL_REPORT.md` — Methodology, validation evidence, benchmark tables, failure taxonomy, limitations
- `/docs` — OpenAPI interactive documentation (when server running)