"""Multi-provider LLM service supporting OpenRouter, Ollama, OpenAI, and Gravity platform."""

import asyncio
from datetime import datetime, timezone
from enum import Enum
from email.utils import parsedate_to_datetime
import json
import os
import re
from typing import Any, Awaitable, Callable, Literal, Optional, Type, TypeVar, Union, get_args, get_origin
from urllib.parse import urlparse

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError
from pydantic_core import PydanticUndefined

from utils.config import get_config
from utils.logging import logger
from utils.security import _EMAIL_IN_TEXT_RE, mask_secrets

T = TypeVar("T", bound=BaseModel)

STRUCTURED_CALL_MAX_TOKENS = 4096
MAX_WAIT_SECONDS_PER_CREATOR = 90.0
MAX_MODEL_CALLS_PER_CREATOR = 4
MINUTE_LIMIT_MAX_RETRIES = 2
MINUTE_LIMIT_DEFAULT_WAIT_SECONDS = 30.0
MINUTE_LIMIT_RETRY_AFTER_CAP_SECONDS = 65.0
PROVIDER_ERROR_MAX_RETRIES = 2
PROVIDER_ERROR_BACKOFFS = (10.0, 20.0)
ERROR_DIAGNOSIS_EXCERPT_LIMIT = 300

# Single rule table classifying LLM HTTP errors and failure messages.
# Unknown HTTP 429 wording falls through to PROVIDER_ERROR.
ERROR_CLASS_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "AUTH_ERROR",
        (
            "401",
            "403",
            "missing authentication",
            "unauthorized",
            "invalid api key",
            "invalid_api_key",
            "missing-key",
            "authentication",
        ),
    ),
    (
        "DAILY_LIMIT",
        (
            "free-models-per-day",
            "per-day",
            "daily limit",
            "requests per day",
            "insufficient credits",
            "credit limit",
            "quota exceeded for the day",
        ),
    ),
    (
        "MINUTE_LIMIT",
        (
            "free-models-per-min",
            "per-min",
            "per minute",
            "requests per minute",
            "rate limit per min",
        ),
    ),
    (
        "PROVIDER_ERROR",
        (
            "provider returned error",
            "bad gateway",
            "service unavailable",
            "overloaded",
            "timeout",
            "timed out",
            "connect",
            "connection",
            "network",
        ),
    ),
    (
        "UNSUPPORTED_PARAMETER",
        (
            "unsupported value",
            "unsupported_value",
            "unsupported parameter",
            "does not support",
            "not supported with this model",
        ),
    ),
    (
        "PARSE_ERROR",
        (
            "validationerror",
            "jsondecodeerror",
            "unexpected keyword",
            "truncated",
            "schema echo",
            "missing required field",
            "out of range",
            "parse_error",
            "json parse",
            "could not parse",
            "valid json",
        ),
    ),
)

_THINK_TAG_RE = re.compile(r"<(think|thought|reasoning)>.*?</\1>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<(think|thought|reasoning)>", re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def mask_sensitive_error_text(text: str, max_len: int = ERROR_DIAGNOSIS_EXCERPT_LIMIT) -> str:
    """Mask URLs, bearer tokens, emails, and API key prefixes before storing/displaying errors."""
    masked = mask_secrets(text or "", mask_urls=True)
    masked = _EMAIL_IN_TEXT_RE.sub("[REDACTED_EMAIL]", masked)
    return masked[:max_len]


class LLMFailureError(RuntimeError):
    """Structured LLM failure carrying masked HTTP status, headers, excerpt, and error class."""

    def __init__(self, message: str, diagnosis: dict[str, Any]):
        super().__init__(message)
        self.diagnosis = diagnosis


def _extract_relevant_headers(exc: Exception) -> dict[str, str]:
    """Capture Retry-After and X-RateLimit-* headers with canonical HTTP casing."""
    headers: dict[str, str] = {}
    resp = getattr(exc, "response", None)
    raw_headers = getattr(resp, "headers", None) if resp is not None else None
    if raw_headers:
        for k, v in raw_headers.items():
            kl = str(k).lower()
            if kl == "retry-after":
                headers["Retry-After"] = str(v)
            elif kl.startswith("x-ratelimit-"):
                suffix = "-".join(p.capitalize() for p in kl[len("x-ratelimit-") :].split("-"))
                headers[f"X-RateLimit-{suffix}"] = str(v)
    return headers


def _extract_body_excerpt(exc: Exception) -> str:
    """Extract raw response body + OpenRouter error.metadata details cleanly, masked to 300 chars."""
    raw_parts: list[str] = []
    body = getattr(exc, "body", None)
    resp = getattr(exc, "response", None)

    raw_text = ""
    if resp is not None:
        try:
            raw_text = getattr(resp, "text", "") or ""
        except Exception:
            raw_text = ""
    if not raw_text and body is not None:
        raw_text = json.dumps(body, default=str) if isinstance(body, (dict, list)) else str(body)

    parsed_json: Optional[dict[str, Any]] = None
    if isinstance(body, dict):
        parsed_json = body
    elif raw_text.strip().startswith("{"):
        try:
            cand = json.loads(raw_text)
            if isinstance(cand, dict):
                parsed_json = cand
        except Exception:
            parsed_json = None

    if parsed_json and isinstance(parsed_json.get("error"), dict):
        err_obj = parsed_json["error"]
        msg = err_obj.get("message")
        meta = err_obj.get("metadata")
        if msg:
            raw_parts.append(str(msg))
        if isinstance(meta, dict):
            raw_meta = meta.get("raw") or json.dumps(meta, default=str)
            if raw_meta:
                raw_parts.append(f"metadata={raw_meta}")
        elif meta:
            raw_parts.append(f"metadata={meta}")
    elif raw_text:
        raw_parts.append(raw_text)

    if not raw_parts:
        raw_parts.append(str(exc) or type(exc).__name__)

    return mask_sensitive_error_text(" | ".join(raw_parts), max_len=ERROR_DIAGNOSIS_EXCERPT_LIMIT)


def classify_llm_failure(exc: Exception, model: Optional[str] = None) -> dict[str, Any]:
    """Capture HTTP status, headers, masked 300-char excerpt, and error class from an exception."""
    if isinstance(exc, LLMFailureError):
        return dict(exc.diagnosis)

    http_status = getattr(exc, "status_code", None)
    resp = getattr(exc, "response", None)
    if http_status is None and resp is not None:
        http_status = getattr(resp, "status_code", None)

    headers = _extract_relevant_headers(exc)
    excerpt = _extract_body_excerpt(exc)
    hdr_blob = " ".join(f"{k}:{v}" for k, v in headers.items())
    search_blob = f"{type(exc).__name__} {exc} {excerpt} {hdr_blob}".lower()

    rule_map = dict(ERROR_CLASS_RULES)

    if http_status in (401, 403) or any(tok in search_blob for tok in rule_map["AUTH_ERROR"]):
        err_class = "AUTH_ERROR"
    elif (
        any(tok in search_blob for tok in rule_map["UNSUPPORTED_PARAMETER"])
        or (
            http_status == 400
            and any(tok in search_blob for tok in ("temperature", "unsupported", "invalid", "parameter"))
        )
    ):
        err_class = "UNSUPPORTED_PARAMETER"
    elif any(tok in search_blob for tok in rule_map["DAILY_LIMIT"]):
        err_class = "DAILY_LIMIT"
    elif any(tok in search_blob for tok in rule_map["MINUTE_LIMIT"]):
        err_class = "MINUTE_LIMIT"
    elif (
        any(tok in search_blob for tok in rule_map["PROVIDER_ERROR"])
        or http_status == 429
        or (isinstance(http_status, int) and http_status >= 500)
    ):
        err_class = "PROVIDER_ERROR"
    elif isinstance(exc, (TypeError, ValidationError, json.JSONDecodeError)) or any(
        tok in search_blob for tok in rule_map["PARSE_ERROR"]
    ):
        err_class = "PARSE_ERROR"
    else:
        err_class = "OTHER"

    if err_class == "DAILY_LIMIT" and model:
        msg = f"DAILY LIMIT REACHED for {model}: try again after the reset, or use another provider/model ({excerpt})"
    elif err_class == "UNSUPPORTED_PARAMETER" and "temperature" in search_blob:
        msg = f"temperature override not supported by this model ({excerpt})"
    else:
        msg = f"{err_class}: {excerpt}"

    return {
        "error_class": err_class,
        "http_status": http_status,
        "body_excerpt": excerpt,
        "headers": headers,
        "message": msg,
    }


def classify_llm_error(exc: Exception) -> str:
    """Return a short, masked fallback reason string categorizing an LLM error."""
    diag = classify_llm_failure(exc)
    hdr_note = f" [headers={diag['headers']}]" if diag["headers"] else ""
    status_note = f" (HTTP {diag['http_status']})" if diag["http_status"] else ""
    return f"{diag['error_class']}{status_note}: {diag['body_excerpt']}{hdr_note}"


def _extract_retry_after_seconds(exc: Exception) -> Optional[float]:
    """Parse Retry-After header (seconds or HTTP date) from an exception response if present."""
    raw_val: Any = getattr(exc, "retry_after", None)
    resp = getattr(exc, "response", None)
    if raw_val is None and resp is not None:
        headers = getattr(resp, "headers", None) or {}
        for k, v in headers.items():
            if str(k).lower() == "retry-after":
                raw_val = v
                break
    if raw_val is None:
        return None
    text = str(raw_val).strip()
    if not text:
        return None
    try:
        return max(0.0, float(text))
    except ValueError:
        try:
            dt = parsedate_to_datetime(text)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return max(0.0, (dt - datetime.now(timezone.utc)).total_seconds())
        except Exception:
            return None


def _strip_reasoning_blocks(text: str) -> str:
    """Strip closed <think>/<thought>/<reasoning> blocks; raise PARSE_ERROR on unclosed truncated tags."""
    if not text:
        return ""
    cleaned = _THINK_TAG_RE.sub("", text).strip()
    if _UNCLOSED_THINK_RE.search(cleaned):
        raise LLMFailureError(
            "PARSE_ERROR: truncated reasoning block before structured output",
            {
                "error_class": "PARSE_ERROR",
                "http_status": None,
                "body_excerpt": mask_sensitive_error_text(cleaned),
                "headers": {},
                "message": "PARSE_ERROR: truncated reasoning block before structured output",
            },
        )
    return cleaned


def _is_schema_echo(obj: Any) -> bool:
    """Reject outputs that echo the JSON schema itself instead of a populated instance."""
    return isinstance(obj, dict) and ("description" in obj) and ("properties" in obj or "required" in obj)


def _extract_first_json_object(text: str) -> Optional[dict[str, Any]]:
    """Extract the first balanced {...} JSON object from text/fences, or None."""
    candidate_src = text
    m = _FENCE_RE.search(text)
    if m:
        candidate_src = m.group(1).strip()

    start = candidate_src.find("{")
    if start == -1 and candidate_src is not text:
        start = text.find("{")
        candidate_src = text
    if start == -1:
        return None

    depth = 0
    in_str = False
    escape = False
    for idx in range(start, len(candidate_src)):
        ch = candidate_src[idx]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_str:
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                snippet = candidate_src[start : idx + 1]
                try:
                    loaded = json.loads(snippet)
                    return loaded if isinstance(loaded, dict) else None
                except Exception:
                    return None
    return None


def _coerce_line_value(raw_val: str, annotation: Any) -> Any:
    val = raw_val.strip().strip('"').strip("'").strip()
    origin = get_origin(annotation)
    if origin is Union:
        non_none = [a for a in get_args(annotation) if a is not type(None)]
        annotation = non_none[0] if non_none else str
        origin = get_origin(annotation)

    if annotation is bool:
        low = val.lower()
        if low in ("true", "yes", "1"):
            return True
        if low in ("false", "no", "0"):
            return False
        raise ValueError(f"Invalid boolean value '{val}'")
    if annotation is int:
        return int(float(val))
    if annotation is float:
        return float(val)
    if origin is Literal:
        return val
    if origin is list:
        if val.startswith("["):
            return json.loads(val)
        return [x.strip() for x in val.split(",") if x.strip()]
    return val


def _parse_key_value_lines(text: str, schema: Type[T]) -> Optional[dict[str, Any]]:
    """Parse 'key: value' and 'N. key: value' lines for schema fields."""
    fields = schema.model_fields
    pattern = re.compile(
        r"^\s*(?:\d+[\.\)]\s*|[-*]\s*)?(?:\*\*)?([A-Za-z_][A-Za-z0-9_]*)(?:\*\*)?\s*:\s*(.+?)\s*$"
    )
    parsed: dict[str, Any] = {}
    for line in text.splitlines():
        m = pattern.match(line)
        if not m:
            continue
        k, v = m.group(1), m.group(2)
        if k in fields:
            parsed[k] = _coerce_line_value(v, fields[k].annotation)

    if not parsed:
        return None
    for fname, finfo in fields.items():
        if finfo.is_required():
            if fname not in parsed:
                raise ValueError(f"Missing required field '{fname}'")
            if isinstance(parsed[fname], str) and not parsed[fname].strip():
                raise ValueError(f"Empty required string field '{fname}'")
    return parsed


def parse_structured_text(raw_text: str, schema: Type[T]) -> tuple[T, Literal["strict", "json_extract", "lines"]]:
    """Parse raw model text strictly first, then via json_extract and lines last resorts."""
    stripped = _strip_reasoning_blocks(raw_text)
    if not stripped:
        raise LLMFailureError(
            "PARSE_ERROR: empty model response",
            {"error_class": "PARSE_ERROR", "http_status": None, "body_excerpt": "empty response", "headers": {}, "message": "PARSE_ERROR: empty response"},
        )

    # 1. Strict JSON
    if stripped.startswith("{"):
        try:
            raw_obj = json.loads(stripped)
            if _is_schema_echo(raw_obj):
                raise ValueError("Model echoed JSON schema instead of instance (schema echo)")
            validated = schema.model_validate(raw_obj)
            for fname, finfo in schema.model_fields.items():
                if finfo.is_required():
                    val = getattr(validated, fname, None)
                    if isinstance(val, str) and not val.strip():
                        raise ValueError(f"Empty required string field '{fname}'")
            return validated, "strict"
        except LLMFailureError:
            raise
        except Exception as strict_exc:
            if "schema echo" in str(strict_exc).lower():
                raise LLMFailureError(
                    "PARSE_ERROR: schema echo rejected",
                    {"error_class": "PARSE_ERROR", "http_status": None, "body_excerpt": "schema echo rejected", "headers": {}, "message": "PARSE_ERROR: schema echo rejected"},
                ) from strict_exc

    # 2a. Lenient JSON extraction (fences / surrounding prose)
    extracted = _extract_first_json_object(stripped)
    if extracted is not None:
        if _is_schema_echo(extracted):
            raise LLMFailureError(
                "PARSE_ERROR: schema echo rejected",
                {"error_class": "PARSE_ERROR", "http_status": None, "body_excerpt": "schema echo rejected", "headers": {}, "message": "PARSE_ERROR: schema echo rejected"},
            )
        try:
            validated = schema.model_validate(extracted)
            for fname, finfo in schema.model_fields.items():
                if finfo.is_required():
                    val = getattr(validated, fname, None)
                    if isinstance(val, str) and not val.strip():
                        raise ValueError(f"Empty required string field '{fname}'")
            return validated, "json_extract"
        except Exception as exc:
            raise LLMFailureError(
                f"PARSE_ERROR: extracted JSON failed validation ({mask_sensitive_error_text(str(exc))})",
                {"error_class": "PARSE_ERROR", "http_status": None, "body_excerpt": mask_sensitive_error_text(str(exc)), "headers": {}, "message": f"PARSE_ERROR: {mask_sensitive_error_text(str(exc))}"},
            ) from exc

    # 2b. Lenient key:value / numbered-list lines
    try:
        line_dict = _parse_key_value_lines(stripped, schema)
        if line_dict is not None:
            if _is_schema_echo(line_dict):
                raise ValueError("schema echo rejected")
            validated = schema.model_validate(line_dict)
            return validated, "lines"
    except Exception as exc:
        raise LLMFailureError(
            f"PARSE_ERROR: line parsing failed ({mask_sensitive_error_text(str(exc))})",
            {"error_class": "PARSE_ERROR", "http_status": None, "body_excerpt": mask_sensitive_error_text(str(exc)), "headers": {}, "message": f"PARSE_ERROR: {mask_sensitive_error_text(str(exc))}"},
        ) from exc

    excerpt = mask_sensitive_error_text(stripped)
    raise LLMFailureError(
        f"PARSE_ERROR: could not parse structured response ({excerpt})",
        {"error_class": "PARSE_ERROR", "http_status": None, "body_excerpt": excerpt, "headers": {}, "message": f"PARSE_ERROR: {excerpt}"},
    )


def _example_value_for_field(annotation: Any, metadata: list[Any], default_val: Any = PydanticUndefined) -> Any:
    """Build generic placeholder value from field type, range bounds, and enum/literal members."""
    origin = get_origin(annotation)
    if origin is Union:
        non_none = [a for a in get_args(annotation) if a is not type(None)]
        if default_val is None:
            return None
        annotation = non_none[0] if non_none else str
        origin = get_origin(annotation)

    if origin is Literal:
        members = get_args(annotation)
        return members[0] if members else "string"
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        members = list(annotation)
        return members[0].value if members else "string"
    if annotation is bool:
        return True
    if annotation in (int, float):
        lo = None
        hi = None
        for m in metadata or []:
            if hasattr(m, "ge") and m.ge is not None:
                lo = m.ge
            if hasattr(m, "gt") and m.gt is not None:
                lo = m.gt
            if hasattr(m, "le") and m.le is not None:
                hi = m.le
            if hasattr(m, "lt") and m.lt is not None:
                hi = m.lt
        if lo is not None and hi is not None:
            mid = (lo + hi) / 2
            return int(mid) if annotation is int else round(float(mid), 4)
        return 0 if annotation is int else 0.0
    if origin is list:
        elem_args = get_args(annotation)
        elem = _example_value_for_field(elem_args[0], []) if elem_args else "string"
        return [elem] if elem is not None else []
    return "string"


def build_schema_example(schema: Type[BaseModel]) -> dict[str, Any]:
    """Generate and validate a generic placeholder instance dict from a Pydantic schema."""
    payload: dict[str, Any] = {}
    for fname, finfo in schema.model_fields.items():
        if fname in ("reasoning_source", "fallback_reason", "parse_mode") and finfo.default is not PydanticUndefined:
            continue
        payload[fname] = _example_value_for_field(finfo.annotation, list(finfo.metadata or []), finfo.default)
    schema.model_validate(payload)
    return payload


class LLMService:
    """Unified LLM inference gateway with structured output validation."""

    def __init__(
        self,
        config=None,
        sleep_fn: Optional[Callable[[float], Awaitable[Any]]] = None,
        include_format_example: Optional[bool] = None,
        temperature: Optional[float] = None,
    ):
        self._explicit_config = config
        self._client: Optional[ChatOpenAI] = None
        self._sleep = sleep_fn or asyncio.sleep
        self._explicit_include_example = include_format_example
        self._temperature_override: Optional[float] = float(temperature) if temperature is not None else None
        self.request_count: int = 0
        self.last_parse_mode: Optional[Literal["strict", "json_extract", "lines"]] = None

    def resolved_temperature(self) -> Optional[float]:
        """Return explicit evaluation temperature override, or None when using production default (0.3)."""
        return self._temperature_override

    def effective_temperature(self) -> float:
        """Return actual temperature passed to ChatOpenAI (0.3 unless overridden for evals)."""
        return 0.3 if self._temperature_override is None else float(self._temperature_override)

    @property
    def config(self):
        return self._explicit_config or get_config()

    def _should_include_format_example(self) -> bool:
        if self._explicit_include_example is not None:
            return bool(self._explicit_include_example)
        cfg = self.config
        if getattr(cfg, "llm_format_example", False):
            return True
        return os.getenv("LLM_FORMAT_EXAMPLE", "").strip().lower() in ("1", "true", "yes")

    def resolved_provider_host(self) -> str:
        """Return sanitized provider host identifier (never contains keys or secrets)."""
        provider, _ = self.resolve_provider_and_model()
        cfg = self.config
        if provider == "gravity":
            url = cfg.gravity_llm_url or os.getenv("GRAVITY_LLM_URL") or "https://llm.nonprod.gravity.fast/v1"
        elif provider == "openrouter":
            url = cfg.openai_base_url or "https://openrouter.ai/api/v1"
        elif provider == "openai":
            url = cfg.openai_base_url or "https://api.openai.com/v1"
        elif provider == "ollama":
            url = cfg.ollama_base_url or "http://localhost:11434"
        else:
            return provider
        netloc = urlparse(url).netloc.strip().lower()
        return netloc or provider

    def resolve_provider_and_model(self) -> tuple[str, str]:
        """Resolve effective (provider, model_name) without leaking credentials."""
        cfg = self.config
        gateway_url = cfg.gravity_llm_url or os.getenv("GRAVITY_LLM_URL")
        run_token = cfg.gravity_run_token or os.getenv("GRAVITY_RUN_TOKEN")
        explicit_provider = os.getenv("LLM_PROVIDER", "").strip().lower()

        provider = cfg.llm_provider
        # When running under Gravity (GRAVITY_LLM_URL + GRAVITY_RUN_TOKEN set) and no
        # explicit override forced another provider, route through the Gravity gateway.
        if self._explicit_config is None and not explicit_provider and gateway_url and run_token:
            provider = "gravity"

        model_name = cfg.llm_model
        if model_name == "HEURISTIC_ONLY":
            return "heuristic", "HEURISTIC_ONLY"
        if provider == "gravity":
            resolved = (
                model_name
                if (model_name and model_name != "meta-llama/llama-3.3-70b-instruct")
                else "openai/gpt-6-luna"
            )
            return provider, resolved
        if provider == "ollama":
            return provider, (model_name or "llama3.2:latest")
        if provider == "openrouter":
            return provider, (model_name or "meta-llama/llama-3.3-70b-instruct")
        if provider == "openai":
            return provider, (model_name or "gpt-4o-mini")
        if provider == "heuristic":
            return "heuristic", "HEURISTIC_ONLY"
        return (provider or "mock"), (model_name or "mock-model")

    def get_client(self) -> ChatOpenAI:
        """Initialize and return the configured LangChain ChatOpenAI client."""
        if self._client is not None:
            return self._client

        cfg = self.config
        gateway_url = cfg.gravity_llm_url or os.getenv("GRAVITY_LLM_URL")
        run_token = cfg.gravity_run_token or os.getenv("GRAVITY_RUN_TOKEN")
        provider, resolved_model = self.resolve_provider_and_model()
        eff_temp = self.effective_temperature()

        if provider == "gravity":
            token = run_token or "stub-token"
            base_url = gateway_url or "https://llm.nonprod.gravity.fast/v1"
            self._client = ChatOpenAI(
                model=resolved_model,
                base_url=base_url,
                api_key=token,
                max_tokens=STRUCTURED_CALL_MAX_TOKENS,
                temperature=eff_temp,
            )
        elif provider == "ollama":
            base_url = f"{cfg.ollama_base_url.rstrip('/')}/v1"
            self._client = ChatOpenAI(
                model=resolved_model,
                base_url=base_url,
                api_key="ollama",
                max_tokens=STRUCTURED_CALL_MAX_TOKENS,
                temperature=eff_temp,
            )
        elif provider == "openrouter":
            api_key = cfg.openrouter_api_key or os.getenv("OPENROUTER_API_KEY", "")
            base_url = cfg.openai_base_url or "https://openrouter.ai/api/v1"
            self._client = ChatOpenAI(
                model=resolved_model,
                base_url=base_url,
                api_key=api_key or "missing-key",
                max_tokens=STRUCTURED_CALL_MAX_TOKENS,
                temperature=eff_temp,
            )
        elif provider == "openai":
            api_key = cfg.openai_api_key or os.getenv("OPENAI_API_KEY", "")
            base_url = cfg.openai_base_url or "https://api.openai.com/v1"
            self._client = ChatOpenAI(
                model=resolved_model,
                base_url=base_url,
                api_key=api_key or "missing-key",
                max_tokens=STRUCTURED_CALL_MAX_TOKENS,
                temperature=eff_temp,
            )
        else:
            self._client = ChatOpenAI(
                model=resolved_model,
                base_url="http://localhost:11434/v1",
                api_key="mock",
                max_tokens=STRUCTURED_CALL_MAX_TOKENS,
            )

        return self._client

    async def _call_with_retry(
        self,
        op_name: str,
        call_fn: Callable[[], Awaitable[Any]],
        *,
        budget_state: Optional[dict[str, Any]] = None,
    ) -> Any:
        """Apply class-specific retry policies with per-creator call and wait caps."""
        _, model_name = self.resolve_provider_and_model()
        state = budget_state if budget_state is not None else {"calls": 0, "waited": 0.0}
        class_retries = {"MINUTE_LIMIT": 0, "PROVIDER_ERROR": 0}

        while True:
            if state["calls"] >= MAX_MODEL_CALLS_PER_CREATOR:
                raise LLMFailureError(
                    f"PROVIDER_ERROR: max model calls per creator ({MAX_MODEL_CALLS_PER_CREATOR}) reached",
                    {
                        "error_class": "PROVIDER_ERROR",
                        "http_status": None,
                        "body_excerpt": f"max model calls per creator ({MAX_MODEL_CALLS_PER_CREATOR}) reached",
                        "headers": {},
                        "message": f"PROVIDER_ERROR: max model calls per creator ({MAX_MODEL_CALLS_PER_CREATOR}) reached",
                    },
                )

            self.request_count += 1
            state["calls"] += 1
            try:
                return await call_fn()
            except Exception as exc:
                diag = classify_llm_failure(exc, model=model_name)
                err_class = diag["error_class"]

                if err_class in ("DAILY_LIMIT", "AUTH_ERROR", "UNSUPPORTED_PARAMETER", "PARSE_ERROR", "OTHER"):
                    logger.error(f"[{err_class}] during {op_name}: {diag['message']}")
                    raise LLMFailureError(diag["message"], diag) from exc

                if err_class == "MINUTE_LIMIT":
                    if class_retries["MINUTE_LIMIT"] >= MINUTE_LIMIT_MAX_RETRIES:
                        raise LLMFailureError(diag["message"], diag) from exc
                    ra = _extract_retry_after_seconds(exc)
                    delay = min(ra, MINUTE_LIMIT_RETRY_AFTER_CAP_SECONDS) if ra is not None else MINUTE_LIMIT_DEFAULT_WAIT_SECONDS
                    max_retries = MINUTE_LIMIT_MAX_RETRIES
                    retry_num = class_retries["MINUTE_LIMIT"] + 1
                    class_retries["MINUTE_LIMIT"] += 1
                else:  # PROVIDER_ERROR
                    if class_retries["PROVIDER_ERROR"] >= PROVIDER_ERROR_MAX_RETRIES:
                        raise LLMFailureError(diag["message"], diag) from exc
                    idx = class_retries["PROVIDER_ERROR"]
                    delay = PROVIDER_ERROR_BACKOFFS[min(idx, len(PROVIDER_ERROR_BACKOFFS) - 1)]
                    max_retries = PROVIDER_ERROR_MAX_RETRIES
                    retry_num = idx + 1
                    class_retries["PROVIDER_ERROR"] += 1

                if state["waited"] + delay > MAX_WAIT_SECONDS_PER_CREATOR or state["calls"] >= MAX_MODEL_CALLS_PER_CREATOR:
                    logger.warning(
                        f"[{err_class}] per-creator wait/call cap reached (waited={state['waited']}s, next={delay}s, calls={state['calls']}); stopping."
                    )
                    raise LLMFailureError(diag["message"], diag) from exc

                logger.warning(
                    f"[{err_class}] during {op_name} (retry {retry_num}/{max_retries}, status={diag['http_status']}, headers={diag['headers']}): "
                    f"{diag['body_excerpt']} -> waiting {delay}s"
                )
                state["waited"] += delay
                await self._sleep(delay)

    async def generate_text(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 1500,
        _budget_state: Optional[dict[str, Any]] = None,
    ) -> str:
        """Generate unstructured text response."""
        provider, _ = self.resolve_provider_and_model()
        if self._client is None and provider == "heuristic":
            raise RuntimeError("heuristic_only_mode (--allow-heuristic)")
        client = self.get_client()
        messages = []
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        messages.append(HumanMessage(content=prompt))

        try:
            response = await self._call_with_retry(
                "generate_text",
                lambda: client.ainvoke(messages, max_tokens=max_tokens),
                budget_state=_budget_state,
            )
            meta = getattr(response, "response_metadata", None) or {}
            if isinstance(meta, dict) and meta.get("finish_reason") == "length":
                raise LLMFailureError(
                    "PARSE_ERROR: truncated response (finish_reason=length)",
                    {
                        "error_class": "PARSE_ERROR",
                        "http_status": None,
                        "body_excerpt": "truncated response (finish_reason=length)",
                        "headers": {},
                        "message": "PARSE_ERROR: truncated response (finish_reason=length)",
                    },
                )
            return str(getattr(response, "content", response))
        except Exception as e:
            logger.error(f"LLM generation failed: {mask_sensitive_error_text(str(e))}")
            raise

    def _validate_direct_result(self, result: Any, schema: Type[T]) -> tuple[T, Literal["strict", "json_extract", "lines"]]:
        meta = getattr(result, "response_metadata", None) or {}
        if isinstance(meta, dict) and meta.get("finish_reason") == "length":
            raise LLMFailureError(
                "PARSE_ERROR: truncated structured response (finish_reason=length)",
                {"error_class": "PARSE_ERROR", "http_status": None, "body_excerpt": "truncated structured response (finish_reason=length)", "headers": {}, "message": "PARSE_ERROR: truncated structured response"},
            )
        if isinstance(result, schema):
            return result, "strict"
        if isinstance(result, dict):
            if _is_schema_echo(result):
                raise LLMFailureError(
                    "PARSE_ERROR: schema echo rejected",
                    {"error_class": "PARSE_ERROR", "http_status": None, "body_excerpt": "schema echo rejected", "headers": {}, "message": "PARSE_ERROR: schema echo rejected"},
                )
            return schema.model_validate(result), "strict"
        text_content = str(getattr(result, "content", result))
        return parse_structured_text(text_content, schema)

    async def generate_structured(
        self,
        prompt: str,
        schema: Type[T],
        system_prompt: Optional[str] = None,
    ) -> T:
        """Generate and validate a structured response adhering to a Pydantic schema."""
        provider, _ = self.resolve_provider_and_model()
        if self._client is None and provider == "heuristic":
            raise RuntimeError("heuristic_only_mode (--allow-heuristic)")
        client = self.get_client()

        direct_prompt = prompt
        if self._should_include_format_example():
            example_json = json.dumps(build_schema_example(schema))
            direct_prompt = f"{prompt}\n\nExample valid JSON output matching this schema:\n{example_json}"

        messages = []
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        messages.append(HumanMessage(content=direct_prompt))

        budget_state: dict[str, Any] = {"calls": 0, "waited": 0.0}

        try:
            structured_model = client.with_structured_output(schema)
            result = await self._call_with_retry(
                "generate_structured",
                lambda: structured_model.ainvoke(messages),
                budget_state=budget_state,
            )
            validated, mode = self._validate_direct_result(result, schema)
            self.last_parse_mode = mode
            if hasattr(validated, "parse_mode"):
                setattr(validated, "parse_mode", mode)
            return validated
        except Exception as e:
            diag = classify_llm_failure(e)
            if diag["error_class"] != "PARSE_ERROR":
                raise
            if budget_state["calls"] >= MAX_MODEL_CALLS_PER_CREATOR:
                raise
            logger.warning(
                f"[PARSE_ERROR] Structured output failed ({diag['body_excerpt']}). "
                "Attempting single JSON fallback parse with schema example..."
            )
            example_json = json.dumps(build_schema_example(schema))
            json_prompt = (
                f"{prompt}\n\nIMPORTANT: Respond with pure, valid JSON instance (NOT the JSON schema) adhering to this schema:\n"
                f"{json.dumps(schema.model_json_schema())}\nExample valid output:\n{example_json}\n"
                "Do not include markdown codeblocks or backticks."
            )
            raw = await self.generate_text(
                json_prompt,
                system_prompt=system_prompt,
                max_tokens=STRUCTURED_CALL_MAX_TOKENS,
                _budget_state=budget_state,
            )
            validated, mode = parse_structured_text(raw, schema)
            self.last_parse_mode = mode
            if hasattr(validated, "parse_mode"):
                setattr(validated, "parse_mode", mode)
            return validated


_llm_service: Optional[LLMService] = None


def get_llm_service() -> LLMService:
    """Return global LLM service instance."""
    global _llm_service
    if _llm_service is None:
        _llm_service = LLMService()
    return _llm_service


def reset_llm_service() -> None:
    """Reset the cached LLMService singleton (e.g. after reload_config())."""
    global _llm_service
    _llm_service = None
