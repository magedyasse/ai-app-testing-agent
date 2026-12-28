"""FastAPI backend for submitting, monitoring, and cancelling Android test jobs."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, status
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.android.controller import AndroidController
from app.reporting.report import ReportGenerator
from app.services.job_manager import JobManager, JobRequest
from app.storage.database import TERMINAL_JOB_STATUSES, JobStatus, JobStore, TestJob

_DASHBOARD_HTML_PATH = Path(__file__).resolve().parent / "static" / "dashboard.html"


class CreateTestRequest(BaseModel):
    """Input payload for `POST /tests`."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    goal: str = Field(min_length=3, max_length=1000)
    package_name: str = Field(min_length=3, max_length=255)
    apk_path: str | None = None
    reset_before_run: bool = False
    stop_after_run: bool = True
    max_steps: int = Field(default=10, ge=1, le=50)
    timeout_seconds: float = Field(default=180.0, ge=10.0, le=900.0)

    @field_validator("package_name")
    @classmethod
    def _validate_package(cls, value: str) -> str:
        return AndroidController._validate_package_name(value)

    @field_validator("apk_path")
    @classmethod
    def _validate_apk_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        path = Path(value).expanduser().resolve()
        if not path.exists() or not path.is_file() or path.suffix.lower() != ".apk":
            raise ValueError(f"apk_path must point to an existing local .apk file: '{value}'")
        return str(path)


class JobStatusResponse(BaseModel):
    """Summary and lifecycle state returned by `POST /tests` and `GET /tests/{id}`."""

    id: str
    goal: str
    package_name: str
    apk_path: str | None
    status: JobStatus
    test_outcome: str | None
    failure_category: str | None
    summary: str | None
    max_steps: int
    timeout_seconds: float
    created_at: str
    started_at: str | None
    finished_at: str | None
    error_message: str | None

    @classmethod
    def from_job(cls, job: TestJob) -> JobStatusResponse:
        return cls(
            id=job.id,
            goal=job.goal,
            package_name=job.package_name,
            apk_path=job.apk_path,
            status=job.status,
            test_outcome=job.test_outcome,
            failure_category=job.failure_category,
            summary=job.summary,
            max_steps=job.max_steps,
            timeout_seconds=job.timeout_seconds,
            created_at=job.created_at,
            started_at=job.started_at,
            finished_at=job.finished_at,
            error_message=job.error_message,
        )


class JobResultResponse(BaseModel):
    """Detailed result payload returned by `GET /tests/{id}/result`."""

    id: str
    status: JobStatus
    test_outcome: str | None
    failure_category: str | None
    summary: str | None
    error_message: str | None
    result: dict[str, Any] | None


def create_app(
    *,
    job_manager: JobManager | None = None,
    db_path: str | Path | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application with managed worker lifespan."""
    owns_manager = job_manager is None
    resolved_db: str | Path = db_path or os.getenv("DATABASE_PATH") or "ai_testing_agent.db"

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        if app_instance.state.job_manager is None:
            app_instance.state.job_manager = JobManager(JobStore(resolved_db))
        try:
            yield
        finally:
            if owns_manager and app_instance.state.job_manager is not None:
                app_instance.state.job_manager.shutdown(wait=False)
                app_instance.state.job_manager = None

    api = FastAPI(
        title="AI App Testing Agent API",
        version="0.4.0",
        description="Asynchronous REST API for autonomous Android UI test execution.",
        lifespan=lifespan,
    )
    api.state.job_manager = job_manager

    def _manager() -> JobManager:
        if api.state.job_manager is None:
            api.state.job_manager = JobManager(JobStore(resolved_db))
        return api.state.job_manager

    @api.get("/", response_class=HTMLResponse, include_in_schema=False)
    def dashboard() -> HTMLResponse:
        if not _DASHBOARD_HTML_PATH.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Dashboard UI asset not found.",
            )
        return HTMLResponse(content=_DASHBOARD_HTML_PATH.read_text(encoding="utf-8"))

    @api.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @api.post(
        "/tests",
        response_model=JobStatusResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    def submit_test(payload: CreateTestRequest) -> JobStatusResponse:
        job = _manager().submit_job(
            JobRequest(
                goal=payload.goal,
                package_name=payload.package_name,
                apk_path=payload.apk_path,
                reset_before_run=payload.reset_before_run,
                stop_after_run=payload.stop_after_run,
                max_steps=payload.max_steps,
                timeout_seconds=payload.timeout_seconds,
            )
        )
        return JobStatusResponse.from_job(job)

    @api.get("/tests", response_model=list[JobStatusResponse])
    def list_tests(limit: int = Query(default=20, ge=1, le=100)) -> list[JobStatusResponse]:
        return [JobStatusResponse.from_job(job) for job in _manager().list_jobs(limit=limit)]

    @api.get("/tests/{job_id}", response_model=JobStatusResponse)
    def get_test_status(job_id: str) -> JobStatusResponse:
        job = _manager().get_job(job_id)
        if job is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Test job not found.")
        return JobStatusResponse.from_job(job)

    @api.get("/tests/{job_id}/result", response_model=JobResultResponse)
    def get_test_result(job_id: str) -> JobResultResponse:
        job = _manager().get_job(job_id)
        if job is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Test job not found.")
        if job.status not in TERMINAL_JOB_STATUSES:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Test job '{job_id}' is still {job.status}. Poll GET /tests/{job_id} first.",
            )
        return JobResultResponse(
            id=job.id,
            status=job.status,
            test_outcome=job.test_outcome,
            failure_category=job.failure_category,
            summary=job.summary,
            error_message=job.error_message,
            result=job.result,
        )

    @api.post("/tests/{job_id}/cancel", response_model=JobStatusResponse)
    def cancel_test(job_id: str) -> JobStatusResponse:
        job = _manager().cancel_job(job_id)
        if job is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Test job not found.")
        return JobStatusResponse.from_job(job)

    @api.get("/tests/{job_id}/report", response_class=PlainTextResponse)
    def get_test_report_markdown(job_id: str) -> PlainTextResponse:
        job = _manager().get_job(job_id)
        if job is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Test job not found.")
        if job.status not in TERMINAL_JOB_STATUSES:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Test job '{job_id}' is still {job.status}. Report is available after completion.",
            )
        report_data = job.result or {
            "run_id": job.id,
            "goal": job.goal,
            "package_name": job.package_name,
            "status": job.test_outcome or job.status,
            "failure_category": job.failure_category or "none",
            "summary": job.summary or job.error_message or "",
            "failure_explanation": job.error_message,
        }
        markdown = ReportGenerator().render_markdown(report_data)
        return PlainTextResponse(content=markdown, media_type="text/markdown")

    def _find_step_artifact(job_id: str, step_number: int, field_name: str, expected_suffix: str) -> Path:
        job = _manager().get_job(job_id)
        if job is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Test job not found.")
        steps = (job.result or {}).get("steps") or []
        for step in steps:
            if step.get("step_number") == step_number:
                raw_path = step.get(field_name)
                if not raw_path:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail=f"Artifact '{field_name}' not recorded for step {step_number}.",
                    )
                artifact_path = Path(raw_path).resolve()
                if not artifact_path.is_file() or artifact_path.suffix.lower() != expected_suffix:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail=f"Artifact file for step {step_number} is unavailable.",
                    )
                return artifact_path
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Step {step_number} not found for job '{job_id}'.",
        )

    @api.get("/tests/{job_id}/steps/{step_number}/screenshot")
    def get_step_screenshot(job_id: str, step_number: int) -> FileResponse:
        shot_path = _find_step_artifact(job_id, step_number, "screenshot_path", ".png")
        return FileResponse(shot_path, media_type="image/png")

    @api.get("/tests/{job_id}/steps/{step_number}/xml", response_class=PlainTextResponse)
    def get_step_xml(job_id: str, step_number: int) -> PlainTextResponse:
        xml_path = _find_step_artifact(job_id, step_number, "xml_snapshot_path", ".xml")
        return PlainTextResponse(
            content=xml_path.read_text(encoding="utf-8"),
            media_type="application/xml",
        )

    return api


app = create_app()
