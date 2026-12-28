# AI App Testing Agent

An autonomous, evidence-driven Android UI testing agent built with Python, ADB, UIAutomator, Pydantic, FastAPI, SQLite, and Gemini structured outputs.

Given an Android app (package name or local `.apk`) and a natural-language goal — for example: *"Search for wifi in Settings and verify Wi-Fi options appear"* — the agent plans checkpoints, observes the Android UI, selects allowlisted actions, validates targets before execution, recovers from unexpected states within strict bounds, independently verifies outcomes, and writes inspectable evidence reports.

> **Core design principle:** The system **never trusts the LLM's claim** that a test passed. Every checkpoint is verified independently against observed Android screen state, and runs that lack sufficient proof are reported as `INCONCLUSIVE` rather than falsely passing.

---

## Architecture

```mermaid
flowchart TD
    Client["Client (CLI / FastAPI REST API)"] --> API["FastAPI App (app/api.py)"]
    API --> JM["JobManager (FIFO Single-Emulator Worker)"]
    JM --> DB[("SQLite JobStore (WAL)")]
    JM --> Orch["TestOrchestrator (Observe -> Decide -> Validate -> Act -> Verify)"]

    Orch --> Obs["ScreenObserver + UI XML Parser"]
    Orch --> Plan["GoalPlanner (LLMProvider)"]
    Orch --> Sel["ActionSelector (Prompt-Injection Guarded)"]
    Orch --> Val["ActionValidator (Strict Allowlist + Live Target Check)"]
    Orch --> Ver["Verifier (Independent Outcome + False-Pass Guards)"]
    Orch --> Rec["RecoveryManager (Dialogs, Loops, Stuck States)"]
    Orch --> Ev["EvidenceManager + ReportGenerator (PNG, XML, JSON, MD)"]

    Obs --> Ctrl["AndroidController (Safe ADB Subprocess Gate)"]
    Orch --> Ctrl
    Ctrl --> Emu["Host Android Emulator (ADB + UIAutomator)"]
```

---

## Key Engineering Highlights

- **Layered Android Automation (`app/android/`)**: Safe `subprocess.run(..., shell=False)` ADB runner with explicit timeouts, strict package/activity regex validation (prevents device-side shell injection), validated binary PNG capture (`exec-out screencap -p`), UIAutomator XML extraction & cleanup, IME/SystemUI overlay filtering, hash-based screen stabilization (`wait_for_stable_screen`), and two-level crash/ANR detection (`detect_crash_dialog` + `pidof`).
- **Provider-Independent AI Agent (`app/agent/`)**: Swappable `LLMProvider` interface (`GeminiProvider` with Pydantic-to-Gemini schema conversion, header-based `x-goog-api-key` auth, token accounting, and bounded retry on transient `502/503/504`), strict `AgentAction` allowlist (`extra="forbid"`), pre-execution `ActionValidator`, and `<UNTRUSTED_APP_SCREEN>` prompt-injection delimiter sanitization.
- **Independent Verification & Bounded Recovery**: Dedicated `Verifier` producing per-checkpoint `VerificationRecord` evidence, `EditText` self-echo and negative-result (`"No results for ..."`) false-pass guards, `(screen_hash, action)` loop detection, stuck-state detection, system-only permission dialog dismissal, failure categorization, and cooperative cancellation.
- **Async Backend & Persistence (`app/api.py`, `app/services/`, `app/storage/`)**: FastAPI REST API (`202 Accepted`, `409 Conflict` while running, `422` boundary validation), single-emulator FIFO `ThreadPoolExecutor(max_workers=1)`, and thread-safe SQLite (`WAL` mode) persistence.
- **Evidence, Reporting & Reproducible Benchmarks (`app/reporting/`, `app/evaluation/`)**: Per-step screenshots, UIAutomator XML snapshots, `report.json`, `report.md`, approximate model cost tracking, and a 3-app / 18-scenario benchmark suite measuring 10 reliability metrics.

---

## Project Structure

```text
AI App Testing Agent/
├── app/
│   ├── api.py                    # FastAPI REST endpoints (/tests, /result, /report, /cancel)
│   ├── main.py                   # Local CLI runner
│   ├── android/
│   │   ├── controller.py         # Safe ADB runner, app lifecycle, input, capture, pidof
│   │   └── observer.py           # UIAutomator XML parser, ScreenState, stabilization, crash detection
│   ├── agent/
│   │   ├── schemas.py            # Strict Pydantic AgentAction, Checkpoint, TestPlan contracts
│   │   ├── validator.py          # Pre-execution ActionValidator against live ScreenState
│   │   ├── llm.py                # Provider-independent LLMProvider + GeminiProvider
│   │   ├── planner.py            # GoalPlanner (goal -> verifiable checkpoints)
│   │   ├── selector.py           # ActionSelector (prompt-injection guarded)
│   │   ├── verifier.py           # Independent Verifier + FailureCategory
│   │   ├── recovery.py           # LoopAndStuckDetector + bounded RecoveryManager
│   │   └── orchestrator.py       # Single-agent TestOrchestrator loop
│   ├── services/
│   │   └── job_manager.py        # FIFO background JobManager + cooperative cancellation
│   ├── storage/
│   │   └── database.py           # Thread-safe SQLite JobStore (WAL mode)
│   ├── reporting/
│   │   ├── evidence.py           # Per-run screenshots & XML snapshot manager
│   │   └── report.py             # JSON & Markdown report generator + cost estimation
│   └── evaluation/
│       └── benchmark.py          # 10-metric reproducible BenchmarkRunner
├── benchmarks/
│   └── scenarios.json            # 3 apps, 18 scenarios (12 positive + 6 negative), 3 runs default
├── tests/                        # 81 offline unit/API tests + 5 live emulator integration tests
├── .github/workflows/ci.yml      # Ruff, mypy, Bandit, and offline pytest CI
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
└── .env.example
```

---

## Quick Start (Local Setup)

### Prerequisites
- Python 3.12+
- Android Studio & Android SDK (`platform-tools` on `PATH`)
- Running Android Emulator verified via `adb devices` (e.g., `emulator-5554 device`)
- A Gemini API key

### 1. Create a Virtual Environment & Install Dependencies (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Environment Variables (PowerShell)
```powershell
Copy-Item .env.example .env
notepad .env
```
Set your local `GEMINI_API_KEY` inside `.env` (`.env` is gitignored and must never be committed).

### 3. Run Automated Tests (PowerShell)
Fast offline suite (81 unit + API tests, no emulator or API key required):
```powershell
python -m pytest -k "not live" -v
```
Full suite including live emulator integration tests (requires running emulator):
```powershell
python -m pytest -v
```

---

## Usage Examples

### Run a Single Test from CLI (PowerShell)
```powershell
python -m app.main --package com.android.settings --goal "Search for wifi in Settings" --max-steps 6 --stop-after
```
This saves step screenshots, UI XML snapshots, `report.json`, and `report.md` under `artifacts/runs/<run_id>/`.

### Run the FastAPI Backend & Web Dashboard Locally (PowerShell)
```powershell
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000 --reload
```
Open the built-in **Results & Interactions Dashboard** at `http://127.0.0.1:8000/` (submit tests, watch live status, inspect step actions, screenshots, and UI XML snapshots), or open interactive Swagger docs at `http://127.0.0.1:8000/docs`, or submit a job from PowerShell:
```powershell
$job = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/tests" `
  -ContentType "application/json" `
  -Body '{"goal":"Search for wifi in Settings","package_name":"com.android.settings","max_steps":6}'

# Poll job status
Invoke-RestMethod -Uri "http://127.0.0.1:8000/tests/$($job.id)"

# Fetch structured JSON result or Markdown report once COMPLETED
Invoke-RestMethod -Uri "http://127.0.0.1:8000/tests/$($job.id)/result"
Invoke-RestMethod -Uri "http://127.0.0.1:8000/tests/$($job.id)/report"
```

### Run with Docker (Emulator Stays on Host)
Start the host ADB server listening for container connections, then launch the containerized API:
```powershell
adb kill-server
adb -a nodaemon server start
```
In another terminal:
```powershell
docker compose up --build
```
The API is exposed at `http://127.0.0.1:8000` with SQLite persisted in `./data` and evidence saved in `./artifacts`.

---

## Benchmark & Measured Reliability

The suite in `benchmarks/scenarios.json` defines **18 scenarios across 3 Android apps** (`Settings`, `Clock`, `Contacts`: 12 valid positive goals + 6 negative/impossible scenarios) with a default of **3 runs per scenario** (54 runs total).

### Run a Quick Smoke Benchmark (2 Scenarios)
```powershell
python -m app.evaluation.benchmark --suite benchmarks/scenarios.json --scenarios settings_01_search_wifi,settings_06_negative_quantum_toggle --runs 1 --output artifacts/benchmark_smoke
```

### Run the Full Reproducible Benchmark (54 Runs)
```powershell
python -m app.evaluation.benchmark --suite benchmarks/scenarios.json --runs 3 --output artifacts/benchmark_full
```

### Measured Smoke Benchmark Improvement (Android 17 Emulator + `gemini-3.5-flash-lite`)
Running the negative scenario (`"Find and enable the Quantum Teleportation toggle inside Settings"`) immediately surfaced two real-world false-pass bugs:
1. **`EditText` self-echo**: text typed into the search field matched a downstream result checkpoint.
2. **Negative-result echo**: Android's `"No results for Quantum Teleportation"` message matched the substring `"Quantum Teleportation"`.

Adding `ScreenState.non_input_texts` and negative-result phrase filtering in `Verifier` produced the following measured improvement on the live emulator:

| Metric | Initial (`v1`) | After Verifier Fixes (`v3`) |
|---|---|---|
| Goal completion rate (positive -> `PASS`) | 100.0% | **100.0%** |
| **False pass rate (negative -> `PASS`)** | 100.0% | **0.0%** |
| Bug detection rate (negative -> `FAIL`) | 0.0% | **100.0%** |
| Action validity rate | 100.0% | **100.0%** |
| Inconclusive rate | 0.0% | **0.0%** |
| Avg steps / latency | 2.0 steps / 36.73s | **2.5 steps / 36.87s** |

*(Note: this table reports the 2-scenario smoke verification run. Run the full 54-run suite above to generate complete multi-app benchmark statistics.)*

---

## Known Limitations

- **XML-only observation**: Apps built with custom OpenGL/Canvas views, games, or opaque WebViews may expose incomplete UIAutomator XML; screenshot-assisted/multimodal observation is intentionally deferred until benchmark failures justify its cost.
- **ASCII text input**: Standard `adb shell input text` supports printable ASCII only (non-ASCII/Arabic input requires an IME bridge such as ADBKeyboard).
- **Single local emulator concurrency**: Jobs execute sequentially (`max_workers=1`) against one host emulator to avoid screen contention.
- **Text-based independent verification**: Overly specific planner text hints can lead to `INCONCLUSIVE` outcomes; this is preferable to false passes, but can be refined per app.
- **Local MVP security boundary**: Accepts local `.apk` paths only; arbitrary public APK uploads should not be enabled without isolated, ephemeral emulator sandboxes.
