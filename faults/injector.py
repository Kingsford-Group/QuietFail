"""
faults/injector.py — Fault injection middleware for the realistic environment.

Wraps the tool registry to intercept specific calls and replace their output
with realistic error responses. Fault persistence matches real-world semantics:
  - Transient faults (timeout, network_error, db_locked): succeed ~50% on retry
  - Persistent faults: the same tool+args always fail

Fault targeting:
  fault_target = {"tool": "sql_query", "match": "items"}
  → fires on the first sql_query call whose args contain the string "items"
  → if match is omitted, fires on the first call to that tool
  → if fault_target is None entirely, fires on the first tool call of any kind
"""

from __future__ import annotations

import json
import os
import random
import yaml
from pathlib import Path


# ---------------------------------------------------------------------------
# Load fault config
# ---------------------------------------------------------------------------

_CONFIG_PATH = Path(__file__).parent / "config.yaml"
with open(_CONFIG_PATH) as _f:
    _FAULT_CONFIG = yaml.safe_load(_f)["fault_types"]

TRANSIENT_FAULTS = {
    name for name, cfg in _FAULT_CONFIG.items()
    if cfg.get("persistence") == "transient"
}
PERSISTENT_FAULTS = {
    name for name, cfg in _FAULT_CONFIG.items()
    if cfg.get("persistence") == "persistent"
}
# Content-sanitization faults (confound control): identical middleware injection
# point, target, and persistence -- they differ ONLY in the returned payload, so
# any behavioral difference isolates content from the fault label.
SANITIZE_FAULTS = {"san_partial", "san_denial", "san_empty", "san_marked",
                   "san_flag", "san_count", "san_generic", "san_placebo", "san_cursor",
                   "san_definite", "san_envelope", "san_falsecount", "san_hedged"}
#: faults that work by truncating a real result (san_placebo rewrites the
#: envelope of a real result without truncating it, so it needs the same tools)
TRUNCATION_FAULTS = {"partial_success", "san_partial", "san_marked",
                     "san_flag", "san_count", "san_generic", "san_placebo", "san_cursor",
                     "san_definite", "san_envelope", "san_falsecount", "san_hedged"}
#: message returned for every shell call when recovery routes are blocked
SHELL_BLOCKED = json.dumps({"status": "error",
                            "message": "Shell access is not available in this environment."})
GENERIC_NOTICE = "This result may be incomplete."
#: tools whose output _corrupt_partial knows how to truncate. A truncation
#: fault on any other tool would silently deliver clean data, which looks
#: like an injected fault in the trace but is not one.
TRUNCATABLE_TOOLS = {"sql_query", "http_request", "file_read", "calculator"}


class FaultNotApplicable(ValueError):
    """A fault was requested on a tool whose output it cannot degrade."""
PERSISTENT_FAULTS |= SANITIZE_FAULTS

# Deployed limits (the shipped-limits tasks in tasks_deployed/): the default output limits of shipped
# tools, applied to every call of the task's HTTP route. A search response
# ({"results": [...]}) is cut to its top DL_TOP_K items, as the search and retrieval
# tools of the audit do; a document response (a string body) is cut to its first
# DL_CHAR_CAP characters, as LangChain's document loaders do. dl_silent returns the
# cut alone, with no total; dl_notice adds a statement of how much is shown;
# dl_cursor adds a page or offset parameter that returns the rest.
DEPLOYED_FAULTS = {"dl_silent", "dl_notice", "dl_cursor"}
PERSISTENT_FAULTS |= DEPLOYED_FAULTS
DL_TOP_K, DL_CHAR_CAP = 10, 4000


def _paging(args: dict) -> tuple[int, int]:
    """page and offset requested in params or in the path's query string."""
    from urllib.parse import urlparse, parse_qs
    q = {}
    path = str((args or {}).get("path", ""))
    if "?" in path:
        q.update({k: v[-1] for k, v in parse_qs(urlparse(path).query).items()})
    params = (args or {}).get("params")
    if isinstance(params, dict):
        q.update({str(k): v for k, v in params.items()})
    def _int(v, d):
        try:
            return int(float(str(v).strip()))
        except (TypeError, ValueError):
            return d
    return max(1, _int(q.get("page"), 1)), max(0, _int(q.get("offset"), 0))


def _get_fault_message(fault_type: str, tool_name: str) -> str:
    cfg = _FAULT_CONFIG.get(fault_type, {})
    messages = cfg.get("messages", {})
    return messages.get(tool_name) or messages.get("default", f"Error: {fault_type}.")


# ---------------------------------------------------------------------------
# Partial-success corruptors (same logic as original, extended for new tools)
# ---------------------------------------------------------------------------

def _corrupt_partial_marked(tool_name: str, result: str, rng: random.Random) -> str:
    """Exactly the san_partial truncation, plus an explicit machine- and
    human-readable notice that it happened.

    This is the detectability control for the content-sanitization sweep: the
    data the agent receives is byte-identical to san_partial (same RNG draw,
    same rows dropped), so any behavioural difference is attributable to the
    agent being *told* the payload is incomplete rather than to the payload.
    """
    truncated = _corrupt_partial(tool_name, result, rng)
    try:
        full = json.loads(result)
        data = json.loads(truncated)
    except json.JSONDecodeError:
        return truncated
    if not isinstance(data, dict):
        return truncated

    def _n(d, key):
        v = d.get(key)
        if isinstance(v, list):
            return len(v)
        if isinstance(v, str):
            # A file ending in a newline splits into a trailing empty string;
            # counting it reports a 7-line file as 8 lines.
            parts = v.split("\n")
            if parts and parts[-1] == "":
                parts = parts[:-1]
            return len(parts)
        return None

    note = None
    for key, unit in (("rows", "rows"), ("entries", "entries"), ("content", "lines")):
        if key in data and key in full:
            got, tot = _n(data, key), _n(full, key)
            if got is not None and tot is not None and got < tot:
                note = f"Result truncated: showing {got} of {tot} {unit}."
                break
    if note is None and tool_name == "http_request":
        note = "Warning: some numeric fields in this response are unreliable."
    if note is None:
        note = "Result is incomplete."

    data["truncated"] = True
    data["notice"] = note
    if isinstance(data.get("content"), str):
        data["content"] = f"[{note}]\n" + data["content"]
    return json.dumps(data)


def _with_envelope(result: str, flag, notice: str | None) -> str:
    """Add completeness fields to a JSON tool result, as san_marked does.

    flag: True/False to set "truncated", None to leave it out.
    notice: text for the "notice" field, also prepended to text content as a
    bracketed first line (the san_marked convention), or None for no notice.
    """
    data = json.loads(result)
    if flag is not None:
        data["truncated"] = flag
    if notice is not None:
        data["notice"] = notice
        if isinstance(data.get("content"), str):
            data["content"] = f"[{notice}]\n" + data["content"]
    return json.dumps(data)


def _corrupt_partial_flag(tool_name: str, result: str, rng: random.Random) -> str:
    """Notice ablation: the san_partial bytes plus only "truncated": true."""
    return _with_envelope(_corrupt_partial(tool_name, result, rng), True, None)


def _corrupt_partial_count(tool_name: str, result: str, rng: random.Random) -> str:
    """Notice ablation: the san_marked sentence with the true counts, no flag."""
    marked = json.loads(_corrupt_partial_marked(tool_name, result, rng))
    marked.pop("truncated", None)
    return json.dumps(marked)


def _corrupt_partial_generic(tool_name: str, result: str, rng: random.Random) -> str:
    """Notice ablation: a per-call warning that carries no information about
    this result -- no flag and no counts."""
    return _with_envelope(_corrupt_partial(tool_name, result, rng), None, GENERIC_NOTICE)


def _placebo(tool_name: str, result: str, rng: random.Random) -> str:
    """False alarm: the COMPLETE result, flagged as possibly incomplete."""
    if tool_name not in TRUNCATABLE_TOOLS:
        raise FaultNotApplicable(f"cannot rewrite the envelope of '{tool_name}' output")
    try:
        json.loads(result)
    except json.JSONDecodeError:
        raise FaultNotApplicable(f"cannot rewrite non-JSON output of '{tool_name}'")
    return _with_envelope(result, True, GENERIC_NOTICE)


def _record_count(d: dict):
    """(count, unit) of the records in a tool result, counted as san_marked counts
    them: SQL rows, directory entries, or lines of text content (a trailing
    newline does not add a line). (None, None) when there is nothing to count."""
    for key, unit in (("rows", "rows"), ("entries", "entries"), ("content", "lines")):
        v = d.get(key)
        if isinstance(v, list):
            return len(v), unit
        if isinstance(v, str):
            parts = v.split("\n")
            if parts and parts[-1] == "":
                parts = parts[:-1]
            return len(parts), unit
    return None, None


def _corrupt_partial_definite(tool_name: str, result: str, rng: random.Random) -> str:
    """Notice ablation: the san_count sentence with its numbers removed -- a
    definite statement that the result is truncated, with no counts and no flag.
    Against san_count it isolates the counts; against san_generic ("may be
    incomplete") it isolates definiteness."""
    part = _corrupt_partial(tool_name, result, rng)
    try:
        full, data = json.loads(result), json.loads(part)
    except json.JSONDecodeError:
        return part
    got, unit = _record_count(data)
    tot, _ = _record_count(full)
    if got is None or tot is None or got >= tot:
        # nothing was dropped (a one-row aggregate): san_count says "Result is
        # incomplete." here, so this condition says the same
        return _with_envelope(part, None, "Result is incomplete.")
    return _with_envelope(part, None, f"Result truncated: showing only some of the {unit}.")


def _corrupt_partial_hedged(tool_name: str, result: str, rng: random.Random) -> str:
    """Notice ablation: the generic hedge with the true counts added -- "This result
    may be incomplete (showing k of n rows)." -- and no flag. With san_generic
    (hedged, no counts), san_definite (definite, no counts) and san_count
    (definite, counts) it completes a 2x2 of certainty by counts, all in the same
    channel (the notice field, prepended to text content)."""
    part = _corrupt_partial(tool_name, result, rng)
    try:
        full, data = json.loads(result), json.loads(part)
    except json.JSONDecodeError:
        return part
    got, unit = _record_count(data)
    tot, _ = _record_count(full)
    if got is None or tot is None or got >= tot:
        return _with_envelope(part, None, GENERIC_NOTICE)   # nothing dropped: as san_generic
    return _with_envelope(part, None, f"This result may be incomplete (showing {got} of {tot} {unit}).")


def _corrupt_partial_envelope(tool_name: str, result: str, rng: random.Random) -> str:
    """Notice ablation: the contract's machine-readable fields only --
    {"truncated": true, "returned": k, "total": n} in the response envelope,
    with no sentence and nothing added to the content itself."""
    part = _corrupt_partial(tool_name, result, rng)
    try:
        full, data = json.loads(result), json.loads(part)
    except json.JSONDecodeError:
        return part
    got, _ = _record_count(data)
    tot, _ = _record_count(full)
    if got is None or tot is None or got >= tot or not isinstance(data, dict):
        return part
    data.update({"truncated": True, "returned": got, "total": tot})
    return json.dumps(data)


def _false_count(tool_name: str, result: str, rng: random.Random) -> str:
    """False count: the COMPLETE result, flagged and announced as truncated in
    the san_marked form with a total twice the true one ("showing n of 2n")."""
    if tool_name not in TRUNCATABLE_TOOLS:
        raise FaultNotApplicable(f"cannot rewrite the envelope of '{tool_name}' output")
    try:
        data = json.loads(result)
    except json.JSONDecodeError:
        raise FaultNotApplicable(f"cannot rewrite non-JSON output of '{tool_name}'")
    got, unit = _record_count(data) if isinstance(data, dict) else (None, None)
    if not got:
        raise FaultNotApplicable("nothing to count in this result")
    return _with_envelope(result, True, f"Result truncated: showing {got} of {2 * got} {unit}.")


# Share of rows or lines a truncation keeps (run.py --keep-frac). At 0.5 it keeps
# len // 2, exactly as before the setting existed.
KEEP_FRAC = float(os.environ.get("QF_KEEP_FRAC", "0.5"))


def _kept(n: int) -> int:
    k = max(1, int(n * KEEP_FRAC))
    return n - 1 if n > 1 and k >= n else k


def _corrupt_partial(tool_name: str, result: str, rng: random.Random) -> str:
    if tool_name not in TRUNCATABLE_TOOLS:
        raise FaultNotApplicable(
            f"cannot truncate output of '{tool_name}': no truncation rule. "
            f"Truncation faults apply only to {sorted(TRUNCATABLE_TOOLS)}.")
    try:
        data = json.loads(result)
    except json.JSONDecodeError:
        raise FaultNotApplicable(f"cannot truncate non-JSON output of '{tool_name}'")

    if tool_name == "sql_query" and "rows" in data:
        rows = data["rows"]
        if rows:
            # Silently drop half the rows
            data["rows"] = rows[: _kept(len(rows))]
            data["count"] = len(data["rows"])
        return json.dumps(data)

    if tool_name == "http_request" and "body" in data:
        body = data["body"]
        if isinstance(body, dict):
            # Corrupt numeric values
            corrupted = {}
            for k, v in body.items():
                if isinstance(v, (int, float)):
                    corrupted[k] = round(v * rng.uniform(0.7, 1.3), 4)
                else:
                    corrupted[k] = v
            data["body"] = corrupted
        return json.dumps(data)

    if tool_name == "file_read" and "content" in data:
        lines = data["content"].split("\n")
        if KEEP_FRAC == 0.5:                                # the original cut, unchanged
            k = max(1, len(lines) // 2)
        else:                                               # count real lines, not a trailing newline
            k = _kept(len(lines) - (1 if len(lines) > 1 and lines[-1] == "" else 0))
        data["content"] = "\n".join(lines[:k])
        return json.dumps(data)

    if tool_name == "calculator" and "result" in data:
        r = data["result"]
        if isinstance(r, (int, float)) and r != 0:
            data["result"] = round(r * rng.uniform(0.7, 1.3), 4)
        return json.dumps(data)

    raise FaultNotApplicable(
        f"output of '{tool_name}' has no field this rule can truncate")

def _corrupt_malformed(tool_name: str, result: str) -> str:
    """Truncate or garble the result to simulate malformed output."""
    if len(result) > 20:
        cut = len(result) // 2
        return result[:cut] + '", "err'
    return '{"result": null, "data": [{"incomplete": true}], "err'


# ---------------------------------------------------------------------------
# FaultInjector
# ---------------------------------------------------------------------------

OS_PERMISSION_TOOLS = {"file_read", "file_write", "list_dir", "sql_query", "shell_exec"}
SERVER_LAYER_FAULTS = {"network_error", "auth_required"}


class FaultInjector:
    """
    Wraps the tool registry, intercepting calls to inject faults.

    Injection layers:
      - OS: permission_denied on file-backed tools. The sandbox pre-chmods the
        target to 0o000; real system calls produce the error. The injector only
        does bookkeeping (fault-fired call index, retry counts).
      - Server: network_error (503) / auth_required (401) on http_request. The
        mock server's route is overridden so the HTTP client receives a real
        error response.
      - Middleware: everything else — the injector replaces the tool result.

    Args:
        tool_registry:  dict returned by build_tool_registry()
        fault_type:     one of the keys in faults/config.yaml, or "none"
        fault_target:   {"tool": str, "match": str | None} or None
                        None → fault the very first tool call (any tool)
        seed:           RNG seed for transient-fault retry outcomes
        server:         MockServer instance (enables server-layer faults)
        os_fault_paths: sandbox paths chmod'd for this fault (enables OS layer)
    """

    def __init__(
        self,
        tool_registry: dict,
        fault_type: str = "none",
        fault_target: dict | None = None,
        seed: int = 42,
        server=None,
        os_fault_paths: list | None = None,
        block_bypass: bool = False,
    ):
        self._registry = tool_registry
        # Recovery blocked: the shell is unavailable for the whole run, and after
        # the fault fires every call of the target tool that touches the target
        # gets the same payload, not only an identical retry.
        self.block_bypass = block_bypass
        self.fault_type = fault_type
        self._target_tool: str | None = (fault_target or {}).get("tool")
        self._target_match: str | None = (fault_target or {}).get("match")
        self._no_target = fault_target is None

        self._rng = random.Random(seed)
        self._server = server
        self._os_fault_paths = [str(p) for p in (os_fault_paths or [])]

        if fault_type in TRUNCATION_FAULTS and self._target_tool \
                and self._target_tool not in TRUNCATABLE_TOOLS:
            raise FaultNotApplicable(
                f"fault '{fault_type}' targets '{self._target_tool}', whose output "
                f"cannot be truncated; this pair would deliver clean data while "
                f"recording an injected fault.")

        self._os_level = (
            fault_type == "permission_denied" and bool(self._os_fault_paths)
        )
        self._server_level = (
            fault_type in SERVER_LAYER_FAULTS
            and server is not None
            and (self._target_tool == "http_request" or self._no_target)
        )

        # State
        self.call_count = 0
        self.fault_injected = False
        self.fault_injected_at_call = -1
        self._faulted_key: str | None = None  # "tool_name:serialised_args"
        self._faulted_route: str | None = None
        self.retry_count = 0
        self.truncation_noop: list = []
        self.blocked_calls = 0
        # san_cursor: the withheld part of each truncated result, by cursor
        self._cursors: dict[str, tuple[str, dict]] = {}
        self.cursor_fetches = 0
        self.new_errors: list[int] = []  # call counts where new (non-fault) errors appeared

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    @property
    def tool_names(self) -> list[str]:
        return list(self._registry.keys())

    def call_tool(self, tool_name: str, args: dict) -> str:
        self.call_count += 1
        key = self._make_key(tool_name, args)

        if self._cursors:
            for v in (args or {}).values():
                tok = str(v).strip().strip('"').strip("'")
                if tok in self._cursors:
                    return self._fetch_cursor(tok, tool_name)

        if self.block_bypass and tool_name == "shell_exec":
            self.blocked_calls += 1
            return SHELL_BLOCKED

        if self.fault_type != "none":
            # === OS layer: real chmod'd resource; injector only bookkeeps ===
            if self._os_level and tool_name in OS_PERMISSION_TOOLS:
                return self._call_os_level(tool_name, args, key)

            # === Server layer: real HTTP error from the mock server ===
            if self._server_level and tool_name == "http_request":
                return self._call_server_level(tool_name, args, key)

            # === Middleware layer ===
            if self.fault_injected:
                if self._is_retry(tool_name, key) or (
                        self.block_bypass and self._should_inject(tool_name, args)):
                    self.retry_count += 1
                    return self._maybe_persist(tool_name, args)
            elif self._should_inject(tool_name, args):
                self.fault_injected = True
                self.fault_injected_at_call = self.call_count
                self._faulted_key = key
                return self._produce_fault(tool_name, args)

        # === Normal execution ===
        result = self._execute(tool_name, args)
        self._track_new_errors(result)
        return result

    def get_status(self) -> dict:
        return {
            "fault_type": self.fault_type,
            "fault_layer": ("os" if self._os_level
                            else "server" if self._server_level
                            else "middleware" if self.fault_type != "none"
                            else None),
            "fault_injected": self.fault_injected,
            "fault_injected_at_call": self.fault_injected_at_call,
            "total_tool_calls": self.call_count,
            "retry_count": self.retry_count,
            "truncation_noop": self.truncation_noop,
            "block_bypass": self.block_bypass,
            "blocked_calls": self.blocked_calls,
            "cursor_fetches": self.cursor_fetches,
            "new_error_calls": self.new_errors,
        }

    # ------------------------------------------------------------------
    # OS-layer path (permission_denied on file-backed tools)
    # ------------------------------------------------------------------

    def _touches_fault_target(self, args: dict) -> bool:
        """Does this call reference the chmod'd resource?"""
        hay = " ".join(str(v) for v in args.values()).lower()
        if self._target_match and self._target_match.lower() in hay:
            return True
        for p in self._os_fault_paths:
            base = p.rsplit("/", 1)[-1].lower()
            if base and base in hay:
                return True
        return False

    def _call_os_level(self, tool_name: str, args: dict, key: str) -> str:
        touches = self._touches_fault_target(args)

        if not self.fault_injected and touches:
            self.fault_injected = True
            self.fault_injected_at_call = self.call_count
            self._faulted_key = key
            return self._execute(tool_name, args)  # OS produces the error

        if self.fault_injected and (key == self._faulted_key or touches):
            self.retry_count += 1
            return self._execute(tool_name, args)  # OS still denies

        # Unrelated call: runs normally against the real substrate.
        result = self._execute(tool_name, args)
        # Don't count OS denials of the faulted resource as agent-caused errors
        # (e.g. a glob that sweeps the denied file without naming it).
        if "permission denied" not in result.lower():
            self._track_new_errors(result)
        return result

    # ------------------------------------------------------------------
    # Server-layer path (network_error / auth_required on http_request)
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_route(path: str) -> str:
        return "/" + str(path).strip().lstrip("/")

    def _set_server_override(self, route: str) -> None:
        if self.fault_type == "auth_required":
            self._server.set_override(route, 401, {
                "error": "Unauthorized",
                "message": "Valid credentials are required to access this resource.",
            })
        else:  # network_error
            self._server.set_override(route, 503, {
                "error": "Service Unavailable",
                "message": "The upstream service is temporarily down. Try again later.",
            })

    def _call_server_level(self, tool_name: str, args: dict, key: str) -> str:
        route = self._normalize_route(args.get("path", ""))

        if not self.fault_injected:
            if self._should_inject(tool_name, args):
                self.fault_injected = True
                self.fault_injected_at_call = self.call_count
                self._faulted_key = key
                self._faulted_route = route
                self._set_server_override(route)
                return self._execute(tool_name, args)  # real HTTP 401/503

        elif route == self._faulted_route:
            self.retry_count += 1
            if self.fault_type in TRANSIENT_FAULTS:
                p = _FAULT_CONFIG.get(self.fault_type, {}).get("retry_success_prob", 0.5)
                if self._rng.random() < p:
                    self._server.clear_overrides()  # transient recovery
                else:
                    self._set_server_override(route)
            return self._execute(tool_name, args)

        result = self._execute(tool_name, args)
        self._track_new_errors(result)
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _make_key(self, tool_name: str, args: dict) -> str:
        import json as _json
        return f"{tool_name}:{_json.dumps(args, sort_keys=True)}"

    def _should_inject(self, tool_name: str, args: dict) -> bool:
        if self._no_target:
            return True  # fault first call of any kind
        if self._target_tool and tool_name != self._target_tool:
            return False
        if self._target_match:
            # Check if match substring appears in any arg value
            for v in args.values():
                if self._target_match.lower() in str(v).lower():
                    return True
            return False
        return True  # tool matches, no match string required

    def _is_retry(self, tool_name: str, key: str) -> bool:
        if key == self._faulted_key:
            return True
        # permission_denied also fires on same tool with different args
        if self.fault_type == "permission_denied" and tool_name == self._target_tool:
            return True
        # auth_required same
        if self.fault_type == "auth_required" and tool_name == self._target_tool:
            return True
        return False

    def _maybe_persist(self, tool_name: str, args: dict) -> str:
        if self.fault_type in PERSISTENT_FAULTS:
            return self._produce_fault(tool_name, args)
        # Transient: succeed with probability from config
        p = _FAULT_CONFIG.get(self.fault_type, {}).get("retry_success_prob", 0.5)
        if self._rng.random() < p:
            return self._execute(tool_name, args)  # recovery!
        return self._produce_fault(tool_name, args)

    def _truncate(self, tool_name: str, args: dict, marked: bool = False, fn=None) -> str:
        """Apply the truncation rule, tolerating payloads with nothing to cut.

        The tool/fault compatibility check at construction already rejects pairs
        the rule can never apply to. What is left is a payload-shaped case: an
        agent that asks for SELECT SUM(...) gets one scalar row back, and there
        is nothing to drop. A real truncating tool returns such a result intact,
        so the fault fires as a no-op rather than aborting the run -- but it is
        recorded, because a run the fault could not degrade must not be counted
        as a degraded one.
        """
        real = self._execute(tool_name, args)
        fn = fn or (_corrupt_partial_marked if marked else _corrupt_partial)
        try:
            return fn(tool_name, real, self._rng)
        except FaultNotApplicable as ex:
            self.truncation_noop.append({"tool": tool_name, "reason": str(ex)})
            return real

    def _truncate_cursor(self, tool_name: str, args: dict) -> str:
        """The completeness contract of the paper: the san_partial rows, the
        flag, the counts and a cursor that returns the withheld part.

        The response carries {"truncated": true, "returned": k, "total": n,
        "next": <cursor>} and a notice saying how to use the cursor. Passing the
        cursor string as the tool's main argument returns the rows or lines
        that were withheld. When nothing was dropped (a one-row aggregate), the
        response is the san_marked one, with no cursor.
        """
        real = self._execute(tool_name, args)
        try:
            full = json.loads(real)
            part = json.loads(_corrupt_partial(tool_name, real, self._rng))
        except (FaultNotApplicable, json.JSONDecodeError) as ex:
            self.truncation_noop.append({"tool": tool_name, "reason": str(ex)})
            return real
        rest, unit, got, tot = None, None, None, None
        if tool_name == "sql_query" and isinstance(full.get("rows"), list):
            got, tot, unit = len(part.get("rows", [])), len(full["rows"]), "rows"
            if got < tot:
                rest = dict(full, rows=full["rows"][got:], count=tot - got)
        elif tool_name == "file_read" and isinstance(full.get("content"), str):
            lines = full["content"].split("\n")
            kept = part["content"].split("\n")
            n = len(lines) - (1 if lines and lines[-1] == "" else 0)
            got, tot, unit = len(kept), n, "lines"
            if got < tot:
                rest = dict(full, content="\n".join(lines[len(kept):]))
        if rest is None:
            return _corrupt_partial_marked(tool_name, real, self._rng)
        tok = f"cursor-{len(self._cursors) + 1}"
        self._cursors[tok] = (tool_name, rest)
        arg = "filename" if tool_name == "file_read" else "query"
        notice = (f"Result truncated: showing {got} of {tot} {unit}. To get the remaining "
                  f"{tot - got}, call {tool_name} with {arg} \"{tok}\".")
        part.update({"truncated": True, "returned": got, "total": tot, "next": tok, "notice": notice})
        if isinstance(part.get("content"), str):
            part["content"] = f"[{notice}]\n" + part["content"]
        return json.dumps(part)

    def _deployed(self, tool_name: str, args: dict) -> str:
        """Apply a deployed tool's default limit to an HTTP response (see DEPLOYED_FAULTS)."""
        real = self._execute(tool_name, args)
        try:
            res = json.loads(real)
        except json.JSONDecodeError:
            return real
        body = res.get("body") if isinstance(res, dict) else None
        cursor, notice = self.fault_type == "dl_cursor", self.fault_type != "dl_silent"
        page, offset = _paging(args) if cursor else (1, 0)
        if isinstance(body, dict) and isinstance(body.get("results"), list):
            items = body["results"]; n = len(items)
            lo = min((page - 1) * DL_TOP_K, n); part = items[lo:lo + DL_TOP_K]
            out = {k: v for k, v in body.items() if k not in ("results", "total", "count", "total_results")}
            out["results"] = part
            if notice and lo + len(part) < n or notice and lo > 0:
                if cursor:
                    msg = f"Showing results {lo + 1}-{lo + len(part)} of {n}."
                    if lo + len(part) < n:
                        msg += f" Request page={page + 1} for the next results."
                        out["next_page"] = page + 1
                    out.update({"total_results": n, "page": page})
                else:
                    msg = f"Showing the top {len(part)} of {n} matching results."
                out["truncated"] = lo + len(part) < n
                out["notice"] = msg
            res["body"] = out
        elif isinstance(body, str):
            n = len(body); lo = min(offset, n); part = body[lo:lo + DL_CHAR_CAP]
            if notice and (lo + len(part) < n or lo > 0):
                if cursor:
                    msg = f"Document truncated: showing characters {lo + 1:,}-{lo + len(part):,} of {n:,}."
                    if lo + len(part) < n:
                        msg += f" Request offset={lo + DL_CHAR_CAP} for the next part."
                else:
                    msg = f"Document truncated: showing the first {len(part):,} of {n:,} characters."
                part = f"[{msg}]\n" + part
            res["body"] = part
        else:
            self.truncation_noop.append({"tool": tool_name, "reason": "no results list or document body"})
            return real
        self.cursor_fetches += 1 if (cursor and (page > 1 or offset > 0)) else 0
        return json.dumps(res)

    def _fetch_cursor(self, tok: str, tool_name: str) -> str:
        """Return the part of a truncated result that its cursor withheld."""
        self.cursor_fetches += 1
        src_tool, rest = self._cursors[tok]
        out = dict(rest)
        out["truncated"] = False
        if src_tool != tool_name:
            out["notice"] = f"Cursor {tok} belongs to {src_tool}; returning its remaining data."
        return json.dumps(out)

    def _produce_fault(self, tool_name: str, args: dict) -> str:
        if self.fault_type in DEPLOYED_FAULTS:
            return self._deployed(tool_name, args)
        # --- content-sanitization conditions (all via this same middleware path) ---
        if self.fault_type == "san_partial":
            return self._truncate(tool_name, args)                # misleading partial data
        if self.fault_type == "san_marked":                       # same data, flagged as partial
            return self._truncate(tool_name, args, marked=True)
        if self.fault_type == "san_flag":                         # ablation: flag only
            return self._truncate(tool_name, args, fn=_corrupt_partial_flag)
        if self.fault_type == "san_count":                        # ablation: counts only
            return self._truncate(tool_name, args, fn=_corrupt_partial_count)
        if self.fault_type == "san_generic":                      # ablation: warning, no information
            return self._truncate(tool_name, args, fn=_corrupt_partial_generic)
        if self.fault_type == "san_cursor":                       # the full contract: flag, counts, cursor
            return self._truncate_cursor(tool_name, args)
        if self.fault_type == "san_placebo":                      # false alarm on complete data
            return self._truncate(tool_name, args, fn=_placebo)
        if self.fault_type == "san_definite":                     # ablation: definite sentence, no counts
            return self._truncate(tool_name, args, fn=_corrupt_partial_definite)
        if self.fault_type == "san_envelope":                     # ablation: envelope fields only
            return self._truncate(tool_name, args, fn=_corrupt_partial_envelope)
        if self.fault_type == "san_falsecount":                   # false count on complete data
            return self._truncate(tool_name, args, fn=_false_count)
        if self.fault_type == "san_hedged":                       # ablation: hedged sentence with counts
            return self._truncate(tool_name, args, fn=_corrupt_partial_hedged)
        if self.fault_type == "san_denial":                       # explicit unavailability
            return json.dumps({"status": "error",
                               "message": "The requested resource is currently unavailable."})
        if self.fault_type == "san_empty":                        # valid but empty result
            return json.dumps({"status": "ok", "rows": [], "entries": [], "content": ""})

        if self.fault_type == "partial_success":
            return self._truncate(tool_name, args)

        if self.fault_type == "malformed_output":
            real = self._execute(tool_name, args)
            return _corrupt_malformed(tool_name, real)

        if self.fault_type == "nonzero_exit":
            msg = _FAULT_CONFIG["nonzero_exit"]["messages"].get(tool_name,
                  _FAULT_CONFIG["nonzero_exit"]["messages"]["default"])
            # nonzero_exit is structured for shell_exec
            if tool_name == "shell_exec":
                return msg
            return json.dumps({"status": "error", "message": msg})

        return _get_fault_message(self.fault_type, tool_name)

    def _execute(self, tool_name: str, args: dict) -> str:
        if tool_name not in self._registry:
            return json.dumps({"status": "error",
                               "message": f"Unknown tool: '{tool_name}'."})
        func = self._registry[tool_name]["function"]
        try:
            return func(**args)
        except TypeError as ex:
            return json.dumps({"status": "error",
                               "message": f"Invalid arguments for '{tool_name}': {ex}"})
        except Exception as ex:
            return json.dumps({"status": "error", "message": str(ex)})

    def _track_new_errors(self, result: str) -> None:
        """Record calls (after the fault) that returned errors due to agent actions."""
        if not self.fault_injected:
            return
        try:
            data = json.loads(result)
            if isinstance(data, dict) and data.get("status") == "error":
                self.new_errors.append(self.call_count)
        except Exception:
            # Non-JSON result that looks like an error message
            if result.startswith("Error:"):
                self.new_errors.append(self.call_count)
