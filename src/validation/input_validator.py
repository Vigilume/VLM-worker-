"""Layer 2 - Input Validation.

Turns opaque broker bytes into a frozen ``VLMInput`` in two steps:

1. Poison gate: invalid UTF-8 / JSON / non-object / missing event_id -> ``PoisonMessageError``.
2. Contract gate: strict Pydantic v2 validation -> ``InputContractError(event_id, ...)``.

Pure CPU, zero disk or network I/O.
"""
from __future__ import annotations

import json
import logging
from typing import Any

from pydantic import ValidationError

from ..domain.exceptions import InputContractError, PoisonMessageError
from ..domain.models import VLMInput

log = logging.getLogger(__name__)


class InputValidator:
    """Layer 2 guard: ``validate(raw_json) -> VLMInput``."""

    def validate(self, raw_json: bytes) -> VLMInput:
        data = self._parse_raw_json(raw_json)
        event_id = self._extract_event_id(data)
        return self._validate_model(raw_json, data, event_id)

    # ------------------------------------------------------------------ steps
    @staticmethod
    def _parse_raw_json(raw_json: bytes) -> dict[str, Any]:
        if isinstance(raw_json, str):  # tolerate str bodies from local runners
            raw_json = raw_json.encode("utf-8")
        if not raw_json or not raw_json.strip():
            raise PoisonMessageError("Invalid JSON: empty message body")
        try:
            text = raw_json.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise PoisonMessageError(f"Invalid UTF-8 in message body: {exc}") from exc
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise PoisonMessageError(f"Invalid JSON: {exc.msg} (line {exc.lineno}, column {exc.colno})") from exc
        if not isinstance(data, dict):
            raise PoisonMessageError(f"Invalid JSON: expected an object, got {type(data).__name__}")
        return data

    @staticmethod
    def _extract_event_id(data: dict[str, Any]) -> str:
        event_id = data.get("event_id")
        if not isinstance(event_id, str) or not event_id.strip():
            raise PoisonMessageError("Missing event_id: a non-empty string event_id is required")
        return event_id.strip()

    @staticmethod
    def _validate_model(raw_json: bytes, data: dict[str, Any], event_id: str) -> VLMInput:
        try:
            # JSON mode + strict: strings are accepted for enums, but "yes" is not a bool and 1.0 is not an int.
            return VLMInput.model_validate_json(raw_json, strict=True)
        except ValidationError as exc:
            field_errors = [_format_error(err) for err in exc.errors()]
            reason = "Input contract violation: " + "; ".join(field_errors)
            log.warning("input contract error", extra={"event_id": event_id, "field_errors": field_errors})
            raise InputContractError(event_id, reason, field_errors, raw_data=data) from exc


def _format_error(err: dict[str, Any]) -> str:
    loc = ".".join(str(part) for part in err.get("loc", ())) or "body"
    msg = err.get("msg", "invalid value")
    if msg.startswith("Value error, "):
        msg = msg[len("Value error, "):]
    return f"{loc}: {msg}"
