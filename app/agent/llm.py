"""Provider-independent LLM abstraction and Gemini structured-output implementation."""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

import httpx
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

_AI_STUDIO_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
_VERTEX_EXPRESS_BASE_URL = "https://aiplatform.googleapis.com/v1/publishers/google/models"


class LLMError(Exception):
    """Base exception for LLM provider failures."""


class LLMAuthError(LLMError):
    """Raised when API credentials are missing or rejected by the provider."""


class LLMRateLimitError(LLMError):
    """Raised when the provider throttles requests (HTTP 429)."""


class LLMParseError(LLMError):
    """Raised when the LLM returns output that fails Pydantic schema validation."""


@dataclass(frozen=True)
class LLMUsage:
    """Token accounting metadata returned by an LLM call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True)
class LLMResponse(Generic[T]):
    """Validated structured response returned by an LLMProvider."""

    parsed: T
    raw_text: str
    model: str
    usage: LLMUsage


class LLMProvider(ABC):
    """Small provider-independent interface for structured LLM calls."""

    @abstractmethod
    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.0,
    ) -> LLMResponse[T]:
        """Call the model and return a Pydantic-validated instance of `response_model`."""


def _pydantic_to_gemini_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Convert a Pydantic v2 JSON Schema into a Gemini-compatible OpenAPI 3.0 schema."""
    raw_schema = model.model_json_schema()
    defs = raw_schema.get("$defs", {})

    def _transform(node: dict[str, Any]) -> dict[str, Any]:
        if "$ref" in node:
            ref_name = node["$ref"].rsplit("/", maxsplit=1)[-1]
            return _transform(defs[ref_name])

        if "anyOf" in node:
            variants = node["anyOf"]
            non_null = [v for v in variants if v.get("type") != "null"]
            has_null = len(non_null) < len(variants)
            if len(non_null) == 1:
                converted = _transform(non_null[0])
                if has_null:
                    converted["nullable"] = True
                if "description" in node and "description" not in converted:
                    converted["description"] = node["description"]
                return converted

        result: dict[str, Any] = {}
        for key, value in node.items():
            if key in ("$defs", "title", "additionalProperties", "default"):
                continue
            if key == "properties" and isinstance(value, dict):
                result["properties"] = {
                    prop_name: _transform(prop_schema)
                    for prop_name, prop_schema in value.items()
                }
            elif key == "items" and isinstance(value, dict):
                result["items"] = _transform(value)
            else:
                result[key] = value
        return result

    return _transform(raw_schema)


class GeminiProvider(LLMProvider):
    """Gemini REST API provider supporting both AI Studio and Vertex AI Express keys."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        api_mode: str | None = None,
        timeout: float = 30.0,
        max_retries: int = 2,
        http_client: httpx.Client | None = None,
    ) -> None:
        load_dotenv()
        resolved_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
        if not resolved_key:
            raise LLMAuthError(
                "GEMINI_API_KEY is not set. Add it to your local `.env` file or environment."
            )

        self.api_key: str = resolved_key
        self.model: str = (model or os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip()
        self.api_mode: str = (api_mode or os.getenv("GEMINI_API_MODE") or "ai_studio").strip().lower()
        self.timeout = timeout
        self.max_retries = max(0, max_retries)
        self._http_client = http_client

    def _build_endpoint_url(self) -> str:
        """Select the proper Gemini endpoint based on api_mode."""
        if self.api_mode == "vertex_express":
            base = _VERTEX_EXPRESS_BASE_URL
        elif self.api_mode in ("auto", "ai_studio"):
            base = _AI_STUDIO_BASE_URL
        else:
            raise ValueError(
                f"Invalid GEMINI_API_MODE '{self.api_mode}'. "
                "Allowed values: 'ai_studio', 'vertex_express', 'auto'."
            )
        return f"{base}/{self.model}:generateContent"

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.0,
    ) -> LLMResponse[T]:
        url = self._build_endpoint_url()
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json",
                "responseSchema": _pydantic_to_gemini_schema(response_model),
            },
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

        response: httpx.Response | None = None
        for attempt in range(self.max_retries + 1):
            try:
                if self._http_client is not None:
                    response = self._http_client.post(
                        url,
                        json=payload,
                        headers=headers,
                        timeout=self.timeout,
                    )
                else:
                    with httpx.Client(timeout=self.timeout) as client:
                        response = client.post(url, json=payload, headers=headers)
            except httpx.TimeoutException as exc:
                if attempt < self.max_retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise LLMError(f"Gemini request timed out after {self.timeout}s.") from exc
            except httpx.HTTPError as exc:
                raise LLMError(f"Network error while calling Gemini: {exc}") from exc

            if response.status_code in (502, 503, 504) and attempt < self.max_retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            break

        assert response is not None

        if response.status_code in (401, 403):
            raise LLMAuthError(
                f"Gemini rejected the API key (HTTP {response.status_code}): {response.text[:300]}"
            )
        if response.status_code == 429:
            raise LLMRateLimitError(
                f"Gemini rate limit exceeded (HTTP 429): {response.text[:300]}"
            )
        if response.status_code >= 400:
            raise LLMError(
                f"Gemini API error (HTTP {response.status_code}): {response.text[:400]}"
            )

        data = response.json()
        raw_text = self._extract_text(data)
        usage = self._extract_usage(data)

        try:
            parsed = response_model.model_validate_json(raw_text)
        except ValidationError as exc:
            raise LLMParseError(
                f"Gemini output failed {response_model.__name__} validation: {exc}"
            ) from exc

        return LLMResponse(
            parsed=parsed,
            raw_text=raw_text,
            model=self.model,
            usage=usage,
        )

    @staticmethod
    def _extract_text(data: dict[str, Any]) -> str:
        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMParseError(f"Gemini returned no candidates: {data}")
        parts = candidates[0].get("content", {}).get("parts") or []
        texts = [part.get("text", "") for part in parts if isinstance(part, dict)]
        combined = "".join(texts).strip()
        if not combined:
            raise LLMParseError(f"Gemini candidate contained empty text: {candidates[0]}")
        return combined

    @staticmethod
    def _extract_usage(data: dict[str, Any]) -> LLMUsage:
        meta = data.get("usageMetadata") or {}
        return LLMUsage(
            prompt_tokens=int(meta.get("promptTokenCount", 0) or 0),
            completion_tokens=int(meta.get("candidatesTokenCount", 0) or 0),
            total_tokens=int(meta.get("totalTokenCount", 0) or 0),
        )


def create_llm_provider(provider_name: str | None = None) -> LLMProvider:
    """Create the configured LLMProvider instance from environment variables."""
    load_dotenv()
    selected = (provider_name or os.getenv("LLM_PROVIDER") or "gemini").strip().lower()
    if selected == "gemini":
        return GeminiProvider()
    raise ValueError(
        f"Unsupported LLM_PROVIDER '{selected}'. Currently implemented: 'gemini'."
    )
