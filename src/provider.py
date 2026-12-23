"""FunPlus Messages API, execution profiles and safe image handling."""
import base64
import copy
import http.client
import io
import math
import os
from pathlib import Path
import re
import stat
import time
from urllib.parse import urlsplit

from .protocol import (FIXED_FUNPLUS_PROTOCOL, FIXED_PROTOCOL, FUNPLUS_PROTOCOLS,
                       InfrastructureError, canonical_json, retryable_provider_error,
                       safe_error, sha256_json, strict_json)

# Retained in profile hashes for compatibility with existing checkpoints.
CLAUDE_VERSION = "2.1.314"
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_IMAGE_PIXELS = 16 * 1024 * 1024
MAX_REQUEST_BYTES = 32 * 1024 * 1024
MAX_STREAM_BYTES = 8 * 1024 * 1024
FUNPLUS_HOST = "litellm.funplus.com"
FUNPLUS_KEY_ENV = "PLAYABLE_FUNPLUS_API_KEY"
FUNPLUS_MODEL = "funcloud/claude-opus-5-5"
FUNPLUS_TRANSPORT = "funplus_litellm_anthropic_v1"
SCOPES = {"dev", "validation", "test"}
PROFILE_FIELDS = {
    "schema_version",
    "transport",
    "model",
    "reasoning_effort",
    "claude_version",
    "timeout_seconds",
    "protocol_sha256",
    "datasets",
}


def _fail(code="backend_request_failed"):
    raise InfrastructureError(code, stage="request") from None


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def make_profile(model, datasets, effort="medium", *, legacy_funplus=False):
    config = FIXED_FUNPLUS_PROTOCOL if model == FUNPLUS_MODEL and not legacy_funplus else FIXED_PROTOCOL
    return validate_profile(
        {
            "schema_version": 3,
            "transport": FUNPLUS_TRANSPORT,
            "model": model,
            "reasoning_effort": effort,
            "claude_version": CLAUDE_VERSION,
            "timeout_seconds": FIXED_PROTOCOL["turn_timeout_seconds"],
            "protocol_sha256": sha256_json(config),
            "datasets": dict(datasets),
        }
    )


def profile_digest(profile):
    return sha256_json(profile)


def validate_profile(profile, expected_digest=None):
    if not isinstance(profile, dict) or set(profile) != PROFILE_FIELDS:
        _fail("fixed_config_mismatch")
    p = profile
    configs = (*FUNPLUS_PROTOCOLS.values(), FIXED_PROTOCOL) if p["transport"] == FUNPLUS_TRANSPORT else (FIXED_PROTOCOL,)
    if (
        p["schema_version"] != 3
        or not isinstance(p["model"], str)
        or p["transport"] != FUNPLUS_TRANSPORT
        or p["model"] != FUNPLUS_MODEL
        or p["reasoning_effort"] not in {"low", "medium", "high", "xhigh", "max"}
        or p["claude_version"] != CLAUDE_VERSION
        or p["timeout_seconds"] != FIXED_PROTOCOL["turn_timeout_seconds"]
        or p["protocol_sha256"] not in tuple(sha256_json(config) for config in configs)
        or not isinstance(p["datasets"], dict)
        or not p["datasets"]
        or not set(p["datasets"]) <= set(SCOPES)
        or not all(_digest(v) for v in p["datasets"].values())
    ):
        _fail("fixed_config_mismatch")
    if expected_digest is not None and profile_digest(p) != expected_digest:
        _fail("execution_profile_digest_mismatch")
    return copy.deepcopy(p)


ACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["choose", "watch", "inspect", "note"]},
        "candidate": {"type": "string", "enum": ["C1", "C2"]},
        "times_ms": {"type": "array", "items": {"type": "integer"},
                     "description": "Required for inspect; omit for choose."},
        "crop": {"anyOf": [{"type": "null"}, {"type": "array", "items": {"type": "number"}}]},
        "text": {"type": "string", "description": "For note only."},
        "segments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "candidate": {"type": "string", "enum": ["C1", "C2"]},
                    "until_ms": {"type": "integer"},
                    "step_ms": {"type": "integer", "enum": [125, 250, 500, 1000]},
                },
                "required": ["candidate", "until_ms", "step_ms"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["action"],
    "additionalProperties": False,
}


CHOOSE_SCHEMA = {
    "type": "object",
    "properties": {"candidate": {"type": "string", "enum": ["C1", "C2"]}},
    "required": ["candidate"],
    "additionalProperties": False,
}


def _funplus_connection(timeout_seconds):
    proxy_url = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    if not proxy_url:
        return http.client.HTTPSConnection(FUNPLUS_HOST, timeout=timeout_seconds)

    # The isolated Slurm runner exposes its pinned HTTPS CONNECT proxy on loopback.
    # Keep certificate checks and SNI for the gateway, even through that relay.
    proxy = urlsplit(proxy_url)
    if (proxy.scheme != "http" or proxy.hostname != "127.0.0.1"
            or proxy.port is None or proxy.username is not None
            or proxy.path not in ("", "/") or proxy.query or proxy.fragment):
        raise InfrastructureError("fixed_config_mismatch", stage="request")
    connection = http.client.HTTPSConnection(
        proxy.hostname, port=proxy.port, timeout=timeout_seconds
    )
    connection.set_tunnel(FUNPLUS_HOST, port=443)
    return connection


class FunPlusBackend:
    """Send text and PNG images to the FunPlus gateway."""

    budget = None

    response_schema = None
    max_output_tokens = 4096

    def __init__(
        self,
        profile,
        *,
        profile_sha256,
        allowed_scratch_root,
        dataset_scope,
        manifest_sha256,
    ):
        self._profile = validate_profile(profile, expected_digest=profile_sha256)
        self.execution_profile_sha256 = self.profile_sha256 = profile_sha256
        if (
            not _digest(profile_sha256)
            or dataset_scope not in SCOPES
            or self._profile["datasets"].get(dataset_scope) != manifest_sha256
            or not _digest(manifest_sha256)
        ):
            _fail("fixed_config_mismatch")
        self._scope = dataset_scope
        self._scratch = Path(os.path.abspath(allowed_scratch_root))

    def _payload(self, messages):
        if not isinstance(messages, list) or len(messages) < 2:
            _fail()
        system, content, images = [], [], 0
        for index, message in enumerate(messages):
            if (
                not isinstance(message, dict)
                or set(message) != {"role", "content"}
                or message["role"]
                not in ({"system"} if index == 0 else {"user", "assistant"})
                or not isinstance(message["content"], list)
            ):
                _fail()
            if index:
                content.append(
                    {"type": "text", "text": "\nTranscript role: " + message["role"]}
                )
            for block in message["content"]:
                if not isinstance(block, dict):
                    _fail()
                if (
                    set(block) == {"type", "text"}
                    and block["type"] == "text"
                    and isinstance(block["text"], str)
                ):
                    if index == 0:
                        system.append(block["text"])
                    else:
                        content.append(block)
                elif (
                    set(block) == {"type", "path"}
                    and block["type"] == "image"
                    and message["role"] == "user"
                ):
                    images += 1
                    if images > FIXED_PROTOCOL["max_observation_frames"]:
                        _fail()
                    content.append(self._png(block["path"]))
                else:
                    _fail()
        if (
            not system
            or len(canonical_json([system, content]).encode())
            > MAX_REQUEST_BYTES - 16384
        ):
            _fail()
        return "\n".join(system), content

    def _png(self, supplied_path):
        """Read only a regular PNG beneath trusted scratch, without symlink traversal.

        Decode and re-encode pixels to prevent metadata and trailing payloads
        from leaving the host. No image is displayed or persisted by this layer.
        """
        descriptor = None
        try:
            if (
                not isinstance(supplied_path, str)
                or not Path(supplied_path).is_absolute()
            ):
                _fail("backend_request_failed")
            path = Path(os.path.abspath(supplied_path))
            parts = path.relative_to(self._scratch).parts
            if not parts or path.suffix.lower() != ".png":
                _fail("backend_request_failed")
            # Open from / with O_NOFOLLOW at every step, including scratch's
            # ancestors, closing the path-check/use race on each directory.
            descriptor = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
            for component in self._scratch.parts[1:]:
                next_descriptor = os.open(
                    component,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                    dir_fd=descriptor,
                )
                os.close(descriptor)
                descriptor = next_descriptor
            for component in parts[:-1]:
                next_descriptor = os.open(
                    component,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                    dir_fd=descriptor,
                )
                os.close(descriptor)
                descriptor = next_descriptor
            file_descriptor = os.open(
                parts[-1],
                os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                dir_fd=descriptor,
            )
            with os.fdopen(file_descriptor, "rb") as stream:
                metadata = os.fstat(stream.fileno())
                if (
                    not stat.S_ISREG(metadata.st_mode)
                    or metadata.st_nlink != 1
                    or metadata.st_size > MAX_IMAGE_BYTES
                ):
                    _fail("backend_request_failed")
                raw = stream.read(MAX_IMAGE_BYTES + 1)
            if len(raw) > MAX_IMAGE_BYTES or not raw.startswith(b"\x89PNG\r\n\x1a\n"):
                _fail("backend_request_failed")
            from PIL import Image

            with Image.open(io.BytesIO(raw)) as source:
                if (
                    source.format != "PNG"
                    or source.width * source.height > MAX_IMAGE_PIXELS
                    or getattr(source, "n_frames", 1) != 1
                ):
                    _fail("backend_request_failed")
                pixels = source.convert("RGB")
                pixels.info.clear()
                output = io.BytesIO()
                pixels.save(output, format="PNG")
                encoded = output.getvalue()
            if len(encoded) > MAX_IMAGE_BYTES:
                _fail("backend_request_failed")
            return {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": base64.b64encode(encoded).decode("ascii"),
                },
            }
        except InfrastructureError:
            raise
        except Exception:
            _fail("backend_request_failed")
        finally:
            if descriptor is not None:
                os.close(descriptor)

    def respond(self, messages, *, timeout_seconds, max_response_characters, max_response_bytes):
        started = time.monotonic()
        self.request_metadata = {"stage": "build_request"}
        key = os.environ.get(FUNPLUS_KEY_ENV)
        if not key:
            raise InfrastructureError("backend_request_failed", stage="request")
        system, content = self._payload(messages)
        fixed = any(self._profile["protocol_sha256"] == sha256_json(config)
                    for config in FUNPLUS_PROTOCOLS.values())
        choose_only = fixed and self.response_schema is None
        schema = self.response_schema or (CHOOSE_SCHEMA if fixed else ACTION_SCHEMA)
        payload = canonical_json({
            "model": self._profile["model"],
            "system": system,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": self.max_output_tokens,
            "output_config": {
                "effort": self._profile["reasoning_effort"],
                "format": {"type": "json_schema", "schema": schema},
            },
        }).encode()
        self.request_metadata.update(stage="send_request", request_bytes=len(payload))
        if FunPlusBackend.budget is None:
            raise InfrastructureError("api_budget_exhausted", stage="request")
        with FunPlusBackend.budget.request(self.request_metadata):
            result = self._send(payload, key, started, timeout_seconds)
        if not isinstance(result, dict) or result.get("model") != self._profile["model"]:
            raise InfrastructureError("backend_response_invalid", stage="request")
        usage = result.get("usage")
        input_fields = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        if not isinstance(usage, dict) or not {"input_tokens", "output_tokens"} <= usage.keys():
            raise InfrastructureError("backend_usage_invalid", stage="request")
        if any(type(usage.get(field, 0)) is not int or usage.get(field, 0) < 0
               for field in (*input_fields, "output_tokens")):
            raise InfrastructureError("backend_usage_invalid", stage="request")
        counters = {
            "input_tokens": sum(usage.get(field, 0) for field in input_fields),
            "output_tokens": usage["output_tokens"],
        }
        blocks = result.get("content")
        if (result.get("stop_reason") != "end_turn" or not isinstance(blocks, list)
                or any(not isinstance(block, dict)
                       or block.get("type") not in {"text", "thinking", "redacted_thinking"}
                       or (block["type"] == "text" and not isinstance(block.get("text"), str))
                       for block in blocks)):
            raise InfrastructureError("backend_response_invalid", stage="request", charged_usage=counters)
        text = "".join(block["text"] for block in blocks if block["type"] == "text")
        if choose_only:
            try:
                answer = strict_json(text)
            except ValueError:
                answer = None
            if isinstance(answer, dict) and set(answer) == {"candidate"} and answer["candidate"] in ("C1", "C2"):
                self.request_metadata["raw_choice"] = text
                text = canonical_json({"action": "choose", "candidate": answer["candidate"]})
        self.request_metadata["stage"] = "complete"
        return {"text": text, **counters}


    def _send(self, payload, key, started, timeout_seconds):
        connection = _funplus_connection(timeout_seconds)
        try:
            connection.request("POST", "/v1/messages", payload, {
                "Authorization": "Bearer " + key,
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01",
            })
            self.request_metadata.update(stage="await_headers", sent_seconds=time.monotonic() - started)
            response = connection.getresponse()
            self.request_metadata.update(stage="headers_received", http_status=response.status,
                                         headers_seconds=time.monotonic() - started)
            request_id = response.getheader("x-litellm-call-id") or response.getheader("request-id")
            if request_id:
                self.request_metadata["request_id"] = request_id[:256]
            try:
                cost = float(response.getheader("x-litellm-response-cost"))
            except (TypeError, ValueError):
                pass
            else:
                if math.isfinite(cost) and cost >= 0:
                    self.request_metadata["response_cost_usd"] = cost
            if response.status != 200:
                raise InfrastructureError("backend_http_error", stage="request", http_status=response.status)
            self.request_metadata["stage"] = "read_body"
            raw = response.read(MAX_STREAM_BYTES + 1)
            self.request_metadata.update(stage="parse_response", body_seconds=time.monotonic() - started)
            if len(raw) > MAX_STREAM_BYTES:
                raise ValueError("oversized API response")
            return strict_json(raw.decode())
        except InfrastructureError:
            raise
        except TimeoutError:
            raise InfrastructureError("backend_turn_timeout", stage="request") from None
        except (OSError, http.client.HTTPException):
            raise InfrastructureError("backend_transport_error", stage="request") from None
        except ValueError:
            raise InfrastructureError("backend_response_invalid", stage="request") from None
        finally:
            connection.close()

def select_backend(profile):
    if profile["transport"] != FUNPLUS_TRANSPORT:
        _fail("fixed_config_mismatch")
    return FunPlusBackend


def structured_call(backend, system, content, schema, audit_path, phase, *, validate=None):
    """Share bounded retries, usage logging and structured output across text tasks."""
    backend.response_schema = {"type": "object", "properties": schema, "required": list(schema),
                               "additionalProperties": False}
    messages = [{"role": "system", "content": [{"type": "text", "text": system}]},
                {"role": "user", "content": content}]
    for attempt in range(1, 5):
        started = time.monotonic()
        record = {"phase": phase, "attempt": attempt,
                  "images": sum(block["type"] == "image" for block in content)}
        try:
            response = backend.respond(messages, timeout_seconds=300,
                                       max_response_characters=16384, max_response_bytes=65536)
            record.update(response)
            try:
                parsed = strict_json(response["text"])
                return validate(parsed) if validate else parsed
            except (ValueError, KeyError, TypeError) as exc:
                raise InfrastructureError("backend_response_invalid", stage="request") from exc
        except InfrastructureError as error:
            record.update(error=safe_error(error)["code"], http_status=error.http_status,
                          charged_usage=error.charged_usage)
            if attempt == 4 or not retryable_provider_error(error, native_video=True):
                raise
        finally:
            with audit_path.open("a", encoding="utf-8") as output:
                output.write(canonical_json({**record, "provider": backend.request_metadata,
                                             "elapsed_seconds": time.monotonic() - started}) + "\n")
        time.sleep(20 * attempt)
    raise RuntimeError("Structured request retries exhausted")
