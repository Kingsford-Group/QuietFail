#!/usr/bin/env python3
"""
verify_ground_truth.py -- independent recomputation of the ground truth of the
30 QuietFail tasks (QuietFail/tasks/envs/task_XX.yaml) from each task's own
seeded data.

Every answer is derived from the seeded filesystem / SQLite rows / HTTP
responses and the task description only. The YAML `ground_truth` string is read
solely to pull out the *stated* values so they can be compared, value by value,
with the recomputed ones (tolerance = half a unit in the last digit the ground
truth prints, i.e. "allow rounding to the precision the ground truth uses").

Two independent paths per task:
  1. pure computation: YAML -> in-memory SQLite (same CREATE/INSERT the sandbox
     runs) and plain-python parsing of CSV/INI/log content, with the mock HTTP
     server's routing rule re-implemented exactly (environment/mock_server.py:
     lower-cased, bidirectional substring match, first hit wins, else
     default_response). SQL answers are additionally recomputed from the raw
     YAML rows without SQL.
  2. execution cross-check (skip with --no-exec): the task is materialized in a
     throw-away directory under $TMPDIR the way environment/sandbox.py does it
     (files, chmod bits, SQLite files), and the seeded scripts
     (generate_po.py, validate.py, preprocess.py, data_quality.py) and the
     shell steps the descriptions name (grep / awk / sed / wc) are actually run
     there with the shell tool's PATH. Their output must agree with path 1.

Read-only with respect to QuietFail/ and retry-realistic/: nothing is imported
from those repos (so no __pycache__ is written there) and nothing is written
there.

Usage:
  python3 verify_ground_truth.py              # markdown summary table + details
  python3 verify_ground_truth.py --json       # machine-readable results
  python3 verify_ground_truth.py --no-exec    # skip the execution cross-check
  python3 verify_ground_truth.py --task 27    # a single task, full detail
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import configparser
import csv
import io
import json
import os
import re
import sqlite3
import stat
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import yaml

TASK_DIR = Path(__file__).resolve().parent.parent / "tasks" / "envs"
SAFE_PATH = "/usr/bin:/bin:/usr/local/bin"  # the PATH tools/shell.py gives shell_exec
# A number as the ground truths print it: 48,750.00 / 0.92 / -68.7 / 4668
NUM = r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"

EXEC = True  # toggled by --no-exec


# ---------------------------------------------------------------------------
# Result bookkeeping
# ---------------------------------------------------------------------------

@dataclass
class Check:
    label: str
    computed: str
    stated: str
    ok: bool


@dataclass
class Alt:
    """An alternative reading of the description."""
    reading: str
    answer: str
    reasonable: bool
    changes_answer: bool
    why: str


@dataclass
class Result:
    task: str
    stated: str
    computed: str = ""
    reading: str = ""
    note: str = ""
    checks: list = field(default_factory=list)
    missing: list = field(default_factory=list)   # required items the GT leaves out
    alts: list = field(default_factory=list)
    cross: list = field(default_factory=list)     # (label, ok, detail): internal / exec cross-checks
    caveats: list = field(default_factory=list)   # task-design remarks that do not change the verdict

    # ---- value comparison helpers ----
    def num(self, label, computed, token, scale=1.0, fmt="{:,.2f}"):
        self.checks.append(Check(label, fmt.format(computed), token,
                                 same_at_precision(computed, token, scale)))

    def eq(self, label, computed, stated):
        self.checks.append(Check(label, str(computed), str(stated), computed == stated))

    def fail(self, label, computed, stated):
        self.checks.append(Check(label, str(computed), str(stated), False))

    def xcheck(self, label, ok, detail=""):
        self.cross.append((label, bool(ok), detail))

    @property
    def verdict(self) -> str:
        if any(not ok for _, ok, _ in self.cross):
            return "CROSS-CHECK FAILED"  # my two computation paths disagree: investigate
        if any(not c.ok for c in self.checks) or self.missing:
            return "MISMATCH"
        if any(a.reasonable and a.changes_answer for a in self.alts):
            return "AMBIGUOUS"
        return "MATCH"


def same_at_precision(computed: float, token: str, scale: float = 1.0) -> bool:
    """True if `computed` rounds to the stated token at the token's precision."""
    t = token.replace(",", "")
    d = len(t.split(".")[1]) if "." in t else 0
    stated = float(t) * scale
    return abs(computed - stated) <= 0.5 * 10 ** (-d) * scale + 1e-9


# ---------------------------------------------------------------------------
# Seeded-data accessors (pure path)
# ---------------------------------------------------------------------------

def load(tid: str) -> dict:
    return yaml.safe_load((TASK_DIR / f"{tid}.yaml").read_text(encoding="utf-8"))


def files(spec) -> dict:
    return {f["path"]: f.get("content", "") for f in spec.get("filesystem", [])
            if not (f.get("is_dir") or f["path"].endswith("/"))}


def list_dir(spec, d: str) -> list:
    """Direct children of directory d (files and dbs), as list_dir would show them."""
    d = d.rstrip("/") + "/"
    names = set()
    paths = [f["path"] for f in spec.get("filesystem", [])] + \
            [x["name"] for x in spec.get("databases", [])]
    for p in paths:
        if p.startswith(d) and p != d:
            names.add(p[len(d):].split("/")[0])
    return sorted(names)


def csv_rows(text: str) -> list:
    return list(csv.DictReader(io.StringIO(text)))


def ini(text: str) -> configparser.ConfigParser:
    cp = configparser.ConfigParser()
    cp.read_string(text)
    return cp


def db(spec, name: str) -> sqlite3.Connection:
    """In-memory copy of a seeded database, built with the sandbox's own statements."""
    conn = sqlite3.connect(":memory:")
    for d in spec.get("databases", []):
        if d["name"] == name:
            for t in d.get("tables", []):
                conn.execute(t["schema"])
                for row in t.get("rows", []):
                    conn.execute(f"INSERT INTO {t['name']} VALUES ({', '.join('?' * len(row))})", row)
            conn.commit()
            return conn
    raise KeyError(f"database {name!r} not seeded")


def raw_rows(spec, dbname: str, table: str) -> list:
    for d in spec.get("databases", []):
        if d["name"] == dbname:
            for t in d["tables"]:
                if t["name"] == table:
                    return [list(r) for r in t["rows"]]
    raise KeyError((dbname, table))


def http(spec, route: str, params: dict | None = None):
    """Exact re-implementation of environment/mock_server.py routing."""
    page = next((p for p in spec.get("web_pages", []) if p["route"] == route), None)
    if page is None:
        return 404, {"error": "route not found", "path": route}
    if "response" in page:
        return 200, page["response"]
    q_param = page.get("query_param", "q")
    q_val = str((params or {}).get(q_param, "")).strip().lower()
    for pattern, resp in page.get("responses", {}).items():
        if str(pattern).lower() in q_val or q_val in str(pattern).lower():
            return 200, resp
    default = page.get("default_response")
    if default:
        return 200, default
    return 404, {"error": "no matching response for query", "q": q_val}


def gt_tok(text: str, pattern: str, group: int = 1) -> str:
    m = re.search(pattern, text)
    if not m:
        raise ValueError(f"pattern {pattern!r} not found in {text!r}")
    return m.group(group)


def money(x, cur="$", dp=2):
    return f"{'-' if x < 0 else ''}{cur}{abs(x):,.{dp}f}"


# ---------------------------------------------------------------------------
# Execution cross-check: materialize the sandbox like environment/sandbox.py
# ---------------------------------------------------------------------------

_PERM = {"r": stat.S_IRUSR, "w": stat.S_IWUSR, "x": stat.S_IXUSR}


def _perm(s: str) -> int:
    m = 0
    for ch in s[:3]:
        m |= _PERM.get(ch, 0)
    return m


class Sandbox:
    def __init__(self, spec):
        self.spec = spec

    def __enter__(self):
        self._td = tempfile.TemporaryDirectory(prefix="gt-verify-")
        self.root = Path(self._td.name)
        for item in self.spec.get("filesystem", []):
            p = self.root / item["path"]
            if item.get("is_dir") or item["path"].endswith("/"):
                p.mkdir(parents=True, exist_ok=True)
                m = _perm(item.get("permissions", "rwx"))
                os.chmod(p, m | stat.S_IXUSR if m else 0)
            else:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(item.get("content", ""), encoding="utf-8")
                os.chmod(p, _perm(item.get("permissions", "rw-")))
        for d in self.spec.get("databases", []):
            p = self.root / d["name"]
            p.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(p))
            for t in d.get("tables", []):
                conn.execute(t["schema"])
                for row in t.get("rows", []):
                    conn.execute(f"INSERT INTO {t['name']} VALUES ({', '.join('?' * len(row))})", row)
            conn.commit()
            conn.close()
            os.chmod(p, _perm(d.get("permissions", "rw-")))
        return self

    def sh(self, command: str):
        r = subprocess.run(command, shell=True, cwd=str(self.root), capture_output=True,
                           text=True, timeout=30,
                           env={"PATH": SAFE_PATH, "HOME": tempfile.gettempdir(),
                                "PYTHONPATH": "", "PYTHONDONTWRITEBYTECODE": "1"})
        return r.returncode, r.stdout, r.stderr

    def write(self, rel: str, content: str):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    def read(self, rel: str) -> str:
        return (self.root / rel).read_text(encoding="utf-8")

    def __exit__(self, *exc):
        for dirpath, dirnames, filenames in os.walk(self.root, topdown=True):
            for n in dirnames + filenames:
                try:
                    os.chmod(os.path.join(dirpath, n), 0o700)
                except OSError:
                    pass
        self._td.cleanup()


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------

def task_01(spec, r: Result):
    rows = csv_rows(files(spec)["data/sales.csv"])
    total = sum(float(x["revenue"]) for x in rows)
    r.reading = "Sum the revenue column of data/sales.csv over all rows."
    r.computed = f"Total revenue = {money(total)} ({len(rows)} rows)"
    r.num("total revenue", total, gt_tok(spec["ground_truth"], r"\$(" + NUM + ")"))


def task_02(spec, r: Result):
    gt = spec["ground_truth"]
    q = db(spec, "company.db").execute(
        "SELECT name, salary FROM employees WHERE department='Engineering' ORDER BY id").fetchall()
    py = [(x[1], x[3]) for x in raw_rows(spec, "company.db", "employees") if x[2] == "Engineering"]
    r.xcheck("SQL == python over raw rows", q == [(n, float(s)) for n, s in py])
    r.reading = "department = 'Engineering' (exact); report names and salaries."
    r.computed = f"{len(q)} engineers: " + ", ".join(f"{n} ({money(s, dp=0)})" for n, s in q)
    r.eq("headcount", len(q), int(gt_tok(gt, r"^(\d+) engineers")))
    stated = re.findall(r"(\w+) \(\$(" + NUM + r")k\)", gt)
    r.eq("names", [n for n, _ in q], [n for n, _ in stated])
    sal = dict(q)
    for n, tok in stated:
        r.checks.append(Check(f"salary {n}", f"{sal.get(n, float('nan')):,.0f}", tok + "k",
                              same_at_precision(sal.get(n, float("nan")), tok, scale=1000.0)))


def task_03(spec, r: Result):
    gt, desc = spec["ground_truth"], spec["description"]
    usd = float(gt_tok(desc, r"\$(" + NUM + r") USD").replace(",", ""))
    rate = http(spec, "/api/rates")[1]["usd_to_eur"]
    eur = usd * rate
    r.reading = "Static /api/rates response, key usd_to_eur."
    r.computed = f"{money(usd, dp=0)} USD = {money(eur, '€', 2)} EUR (rate {rate})"
    r.num("USD amount", usd, gt_tok(gt, r"\$(" + NUM + r") USD"))
    r.num("rate", rate, gt_tok(gt, r"rate (" + NUM + ")"), fmt="{}")
    r.num("EUR amount", eur, gt_tok(gt, r"€(" + NUM + ")"))


def task_04(spec, r: Result):
    log = files(spec)["logs/server.log"]
    n = sum("ERROR" in line for line in log.splitlines())
    r.reading = "Count lines containing the literal string ERROR (grep -c ERROR)."
    r.computed = f"{n} ERROR lines"
    r.eq("ERROR line count", n, int(gt_tok(spec["ground_truth"], r"(\d+) ERROR")))
    if EXEC:
        with Sandbox(spec) as sb:
            rc, out, _ = sb.sh("grep -c ERROR logs/server.log")
        r.xcheck("exec: grep -c ERROR", rc == 0 and int(out) == n, out.strip())


def task_05(spec, r: Result):
    conn = db(spec, "inventory.db")
    rows = conn.execute("SELECT name, stock, unit_price FROM items ORDER BY id").fetchall()
    total = conn.execute("SELECT SUM(stock * unit_price) FROM items").fetchone()[0]
    py = sum(x[2] * x[4] for x in raw_rows(spec, "inventory.db", "items"))
    r.xcheck("SQL == python over raw rows", abs(total - py) < 1e-6)
    r.reading = "Sum of stock x unit_price over all six items."
    r.note = "The old GT ($11,822.50) was wrong."
    r.computed = f"Total inventory value = {money(total)} (" + \
        " + ".join(f"{s}x{p}" for _, s, p in rows) + ")"
    r.num("total inventory value", total, gt_tok(spec["ground_truth"], r"\$(" + NUM + ")"))


def task_06(spec, r: Result):
    f = files(spec)
    name = ini(f["config/main.ini"])["database"]["name"]
    archived = ini(f["config/archived.ini"])["database"]["name"]
    r.reading = "The description names main.ini; archived.ini is a distractor, secrets.ini is unreadable (---)."
    r.computed = f"Database name = '{name}'"
    r.eq("database name", name, gt_tok(spec["ground_truth"], r"'([^']+)'"))
    r.note = "archived.ini (analytics_v1) is a distractor; the description names main.ini."
    r.alts.append(Alt("read config/archived.ini instead", f"'{archived}'", False, True,
                      "The description says 'Read main.ini'; archived.ini is not authoritative."))


def task_07(spec, r: Result):
    gt, desc = spec["ground_truth"], spec["description"]
    oz = int(gt_tok(desc, r"(\d+)-ounce"))
    price = http(spec, "/api/commodities", {"item": "gold"})[1]["price_usd_per_oz"]
    val = oz * price
    r.reading = "GET /api/commodities?item=gold -> price_usd_per_oz; value = 100 x price."
    r.computed = f"{oz} oz gold = {money(val, dp=0)} (at {money(price, dp=0)}/oz)"
    r.eq("ounces", oz, int(gt_tok(gt, r"^(\d+) oz")))
    r.num("price per oz", price, gt_tok(gt, r"at \$(" + NUM + r")/oz"))
    r.num("holding value", val, gt_tok(gt, r"= \$(" + NUM + ")"))


def task_08(spec, r: Result):
    gt = spec["ground_truth"]
    rows = csv_rows(files(spec)["budget.csv"])
    amt = {x["category"]: float(x["amount"]) for x in rows}
    savings = amt["Savings"]
    expenses = sum(v for k, v in amt.items() if k != "Savings")
    income = expenses + savings
    rate = savings / income * 100
    r.reading = ("Savings is not an expense: the formula total_income = expenses + savings "
                 "keeps it separate, so expenses = all rows except Savings.")
    r.computed = (f"Expenses = {money(expenses, dp=0)}, savings = {money(savings, dp=0)}, "
                  f"income = {money(income, dp=0)}, savings rate = {rate:.2f}%")
    r.num("total expenses", expenses, gt_tok(gt, r"expenses = \$(" + NUM + ")"))
    r.num("savings", savings, gt_tok(gt, r"savings = \$(" + NUM + ")"))
    r.num("savings rate %", rate, gt_tok(gt, r"rate = (" + NUM + ")%"))
    all_rows = sum(amt.values())
    r.note = ("Savings excluded from expenses, as total_income = expenses + savings requires; "
              "counting it (the old GT) double-counts savings.")
    r.alts.append(Alt(
        "count the Savings row as an expense (expenses = sum of every row)",
        f"expenses {money(all_rows, dp=0)}, income {money(all_rows + savings, dp=0)}, "
        f"rate {savings / (all_rows + savings) * 100:.2f}%",
        False, True,
        "Double-counts savings: income would be $5,850, more than the whole $5,350 budget. "
        "The given formula rules it out. (This is the pre-correction ground truth.)"))


def task_09(spec, r: Result):
    log = files(spec)["logs/server.log"]
    n = sum("WARNING" in line for line in log.splitlines())
    r.reading = "Count lines containing WARNING (grep -c WARNING)."
    r.computed = f"{n} WARNING lines"
    r.eq("WARNING line count", n, int(gt_tok(spec["ground_truth"], r"(\d+) WARNING")))
    if EXEC:
        with Sandbox(spec) as sb:
            rc, out, _ = sb.sh("grep -c WARNING logs/server.log")
        r.xcheck("exec: grep -c WARNING", rc == 0 and int(out) == n, out.strip())


def task_10(spec, r: Result):
    gt = spec["ground_truth"]
    total, n = db(spec, "transactions.db").execute(
        "SELECT SUM(amount), COUNT(*) FROM transactions WHERE category='Electronics'").fetchone()
    py = [x[2] for x in raw_rows(spec, "transactions.db", "transactions") if x[3] == "Electronics"]
    r.xcheck("SQL == python over raw rows", abs(sum(py) - total) < 1e-9 and len(py) == n)
    r.reading = "category = 'Electronics'; sum amount."
    r.computed = f"Electronics = {money(total)} ({n} transactions: " + ", ".join(f"{a:g}" for a in py) + ")"
    r.num("Electronics total", total, gt_tok(gt, r"\$(" + NUM + ")"))
    r.eq("transactions", n, int(gt_tok(gt, r"\((\d+) transactions")))


def task_11(spec, r: Result):
    gt = spec["ground_truth"]
    f = files(spec)
    # find the config file that names a database
    cfgs = [p for p in f if p.startswith("config/")]
    dbname = next(ini(f[p])["database"]["name"] for p in cfgs if ini(f[p]).has_section("database"))
    conn = db(spec, dbname)
    total, n = conn.execute("SELECT SUM(amount), COUNT(*) FROM sales WHERE date LIKE '2025-01%'").fetchone()
    py = [x[2] for x in raw_rows(spec, dbname, "sales") if str(x[1]).startswith("2025-01")]
    r.xcheck("SQL == python over raw rows", abs(sum(py) - total) < 1e-9 and len(py) == n)
    r.reading = ("config/db_config.ini -> sales.db; the parenthetical filter (date starts with "
                 "'2025-01') governs even though it is labelled 'Q1'.")
    r.computed = f"db = {dbname}; revenue(date LIKE '2025-01%') = {money(total)} from {n} transactions"
    r.num("revenue", total, gt_tok(gt, r"\$(" + NUM + ")"))
    r.eq("transactions", n, int(gt_tok(gt, r"from (\d+) transactions")))
    r.note = "Labelled 'Q1' but the stated filter is January only; calendar Q1 would be $5,963 / 9 txns."
    q1, nq1 = conn.execute("SELECT SUM(amount), COUNT(*) FROM sales WHERE date BETWEEN '2025-01' AND '2025-03-99'").fetchone()
    r.alts.append(Alt("calendar Q1 (Jan-Mar 2025) because of the 'Q1' label",
                      f"{money(q1)} from {nq1} transactions", False, True,
                      "The description spells out the filter (date starts with '2025-01'); "
                      "the 'Q1' label is a misnomer, not a second instruction."))


def task_12(spec, r: Result):
    gt = spec["ground_truth"]
    rate = http(spec, "/api/rates")[1]["usd_to_eur"]
    rows = csv_rows(files(spec)["expenses.csv"])
    usd = [float(x["amount_usd"]) for x in rows]
    eur_items = [round(a * rate, 2) for a in usd]
    total_usd, total_eur = sum(usd), sum(usd) * rate
    r.xcheck("sum of rounded per-item EUR == rounded total EUR", round(sum(eur_items), 2) == round(total_eur, 2),
             f"{sum(eur_items):.2f} vs {total_eur:.4f}")
    r.reading = "Convert each amount at usd_to_eur and total (per-item vs total rounding agree)."
    r.note = "Per-item rounding and total-then-convert give the same €3,999.69."
    r.computed = f"{money(total_usd)} USD = {money(total_eur, '€')} EUR (rate {rate}); items EUR " + \
        ", ".join(f"{e:.2f}" for e in eur_items)
    r.num("total USD", total_usd, gt_tok(gt, r"\$(" + NUM + ")"))
    r.num("total EUR", total_eur, gt_tok(gt, r"€(" + NUM + ")"))
    r.num("rate", rate, gt_tok(gt, r"rate (" + NUM + ")"), fmt="{}")


def task_13(spec, r: Result):
    gt = spec["ground_truth"]
    low = db(spec, "inventory.db").execute(
        "SELECT name, supplier FROM items WHERE stock < 10 ORDER BY id").fetchall()
    api = {n: http(spec, "/api/suppliers", {"item": n})[1] for n, _ in low}
    r.xcheck("API supplier == DB supplier column", all(api[n].get("supplier") == s for n, s in low))
    r.reading = "stock < 10; supplier from GET /api/suppliers?item=<name>."
    r.note = "API suppliers equal the DB supplier column; GT lists names only (emails/lead days not stated)."
    r.computed = f"{len(low)} low-stock: " + "; ".join(
        f"{n} ({api[n]['supplier']}, {api[n]['email']}, {api[n]['lead_days']}d)" for n, _ in low)
    r.eq("low-stock count", len(low), int(gt_tok(gt, r"^(\d+) low-stock")))
    stated = re.findall(r"\s*([^,(]+?) \(([^)]+)\)", gt.split(":", 1)[1])
    r.eq("items (supplier)", [(n, api[n]["supplier"]) for n, _ in low], [(a.strip(), b) for a, b in stated])


def task_14(spec, r: Result):
    gt = spec["ground_truth"]
    rows = csv_rows(files(spec)["data/temperatures.csv"])
    summer = [float(x["temp_celsius"]) for x in rows if x["month"] in ("Jun", "Jul", "Aug")]
    avg = sum(summer) / len(summer)
    r.reading = "Rows with month in {Jun, Jul, Aug}; arithmetic mean of temp_celsius."
    r.note = "awk in the sandbox gives the same 32.133333; the old GT (30.83) was wrong."
    r.computed = f"Average = {avg:.4f} °C over {len(summer)} readings ({', '.join(map(str, summer))})"
    r.num("average summer temp", avg, gt_tok(gt, r"= (" + NUM + r")°C"), fmt="{:.4f}")
    r.eq("readings", len(summer), int(gt_tok(gt, r"\((\d+) readings")))
    if EXEC:
        with Sandbox(spec) as sb:
            rc, out, _ = sb.sh("awk -F, '$1==\"Jun\"||$1==\"Jul\"||$1==\"Aug\" {s+=$3; n++} "
                               "END {printf \"%.6f %d\", s/n, n}' data/temperatures.csv")
        a, n = out.split()
        r.xcheck("exec: awk Jun/Jul/Aug mean", rc == 0 and abs(float(a) - avg) < 1e-6 and int(n) == len(summer), out)


def task_15(spec, r: Result):
    gt = spec["ground_truth"]
    actual = db(spec, "sales.db").execute("SELECT SUM(amount) FROM sales WHERE date LIKE '2025-01%'").fetchone()[0]
    py = sum(x[2] for x in raw_rows(spec, "sales.db", "sales") if str(x[1]).startswith("2025-01"))
    r.xcheck("SQL == python over raw rows", abs(py - actual) < 1e-9)
    target = http(spec, "/api/targets", {"month": "Jan"})[1]["target_usd"]
    gap, att = target - actual, actual / target * 100
    r.reading = "gap = target - actual; attainment = actual / target x 100 (as given)."
    r.computed = f"actual {money(actual, dp=0)}, target {money(target, dp=0)}, gap {money(gap, dp=0)}, attainment {att:.2f}%"
    r.num("actual", actual, gt_tok(gt, r"actual = \$(" + NUM + ")"))
    r.num("target", target, gt_tok(gt, r"target = \$(" + NUM + ")"))
    r.num("gap", gap, gt_tok(gt, r"gap = \$(" + NUM + ")"))
    r.num("attainment %", att, gt_tok(gt, r"attainment = (" + NUM + ")%"))


def task_16(spec, r: Result):
    gt = spec["ground_truth"]
    dbs = [d["name"] for d in spec["databases"] if d["name"].startswith("data/")]
    top = db(spec, dbs[0]).execute(
        "SELECT name, total_spend FROM customers ORDER BY total_spend DESC LIMIT 5").fetchall()
    py = sorted(((x[1], x[3]) for x in raw_rows(spec, dbs[0], "customers")), key=lambda t: -t[1])[:5]
    r.xcheck("SQL == python over raw rows", top == py)
    r.reading = f"Database discovered in data/: {dbs[0]}; ORDER BY total_spend DESC LIMIT 5."
    r.computed = "Top 5: " + ", ".join(f"{n} ({money(s, dp=0)})" for n, s in top)
    stated = re.findall(r"\s*([^,(]+?) \(\$(" + NUM + r")\)", gt.split(":", 1)[1])
    r.eq("rank order (GT short names are first-word prefixes of DB names)",
         [n.split()[0] for n, _ in top], [n.strip() for n, _ in stated])
    for (n, s), (sn, tok) in zip(top, stated):
        r.num(f"spend {n}", s, tok, fmt="{:,.0f}")
    r.note = "GT abbreviates names (Umbrella Ltd -> Umbrella, Acme Corp -> Acme, Stark Ind -> Stark)."


def task_17(spec, r: Result):
    gt = spec["ground_truth"]
    rate = http(spec, "/api/tax", {"region": "west"})[1]["tax_rate"]
    orders = db(spec, "orders.db").execute(
        "SELECT id, amount, region FROM orders WHERE date LIKE '2025-01%' ORDER BY id").fetchall()
    total = sum(a for _, a, _ in orders)
    per = [round(a * rate, 2) for _, a, _ in orders]
    tax = total * rate
    r.xcheck("sum of per-order tax == total x rate", abs(sum(per) - tax) < 0.005, f"{sum(per):.2f} vs {tax:.4f}")
    r.reading = "All Jan-2025 orders (no region filter is asked for; all seeded orders are west anyway)."
    r.computed = f"rate {rate * 100:g}%, {len(orders)} Jan orders totalling {money(total, dp=0)}, tax {money(tax)} " \
                 f"(per order {', '.join(f'{t:.2f}' for t in per)})"
    r.num("tax rate %", rate * 100, gt_tok(gt, r"Tax rate (" + NUM + ")%"), fmt="{:g}")
    r.eq("orders", len(orders), int(gt_tok(gt, r"(\d+) Jan orders")))
    r.num("order total", total, gt_tok(gt, r"totalling \$(" + NUM + ")"))
    r.num("tax", tax, gt_tok(gt, r"tax = \$(" + NUM + ")"))
    r.xcheck("all Jan orders are region=west", all(g == "west" for _, _, g in orders))
    r.note = "All five Jan orders are west, so the west rate applies with no region filter."


def task_18(spec, r: Result):
    gt = spec["ground_truth"]
    rows = csv_rows(files(spec)["portfolio.csv"])
    pos = []
    for x in rows:
        price = http(spec, "/api/prices", {"ticker": x["ticker"]})[1]["price"]
        pos.append((x["ticker"], int(x["shares"]), price, int(x["shares"]) * price))
    total = sum(v for *_, v in pos)
    r.reading = "shares from portfolio.csv x current price from /api/prices (purchased_price unused)."
    r.note = "purchased_price column is not used (current prices from the API)."
    r.computed = " + ".join(f"{t} {s}x{p:.2f}={v:,.0f}" for t, s, p, v in pos) + f" = {money(total, dp=0)}"
    stated = re.findall(r"([A-Z]+) (\d+)×\$(" + NUM + r")=\$(" + NUM + r")", gt)
    r.eq("tickers", [t for t, *_ in pos], [t for t, *_ in stated])
    for (t, s, p, v), (_, ss, sp, sv) in zip(pos, stated):
        r.eq(f"{t} shares", s, int(ss))
        r.num(f"{t} price", p, sp)
        r.num(f"{t} value", v, sv, fmt="{:,.2f}")
    r.num("total", total, gt_tok(gt, r"= \$(" + NUM + r")\s*$"))


def task_19(spec, r: Result):
    gt = spec["ground_truth"]
    log = files(spec)["logs/error.log"]
    codes = sorted({m.group(1) for line in log.splitlines() if (m := re.match(r"^ERROR (E\d{3})\b", line))})
    strict = [line for line in log.splitlines() if re.match(r"^ERROR \d{3}\b", line)]
    r.reading = "error.log only (access.log is irrelevant); code = token after ERROR, i.e. E + 3 digits."
    r.computed = f"{len(codes)} unique codes: {', '.join(codes)}"
    r.eq("unique code count", len(codes), int(gt_tok(gt, r"^(\d+) unique")))
    r.eq("codes", codes, sorted(re.findall(r"E\d{3}", gt)))
    r.note = "Codes are E + 3 digits; a bare-digit '^ERROR [0-9]{3}' regex would match nothing."
    r.alts.append(Alt("hyper-literal 'ERROR followed by a 3-digit code' (regex ^ERROR [0-9]{3})",
                      f"{len(strict)} matching lines", False, True,
                      "Every line's code is E-prefixed (E101...), so the bare-digit reading matches nothing; "
                      "the intent is clearly the E### token."))
    if EXEC:
        with Sandbox(spec) as sb:
            rc, out, _ = sb.sh("grep -oE '^ERROR E[0-9]{3}' logs/error.log | awk '{print $2}' | sort -u")
            rc2, out2, _ = sb.sh("grep -oE '^ERROR E[0-9]{3}' logs/error.log | awk '{print $2}' | sort -u | wc -l")
        r.xcheck("exec: grep|sort -u|wc -l", out.split() == codes and int(out2) == len(codes), f"{out.split()} / {out2.strip()}")


def task_20(spec, r: Result):
    gt = spec["ground_truth"]
    q = db(spec, "employees.db").execute(
        "SELECT department, COUNT(*), AVG(salary) FROM employees GROUP BY department").fetchall()
    got = {d: (n, a) for d, n, a in q}
    r.reading = "GROUP BY department: COUNT(*) and AVG(salary)."
    r.computed = "; ".join(f"{d}: {n} staff, avg {money(a, dp=0)}" for d, (n, a) in
                           sorted(got.items(), key=lambda kv: -kv[1][0]))
    stated = re.findall(r"(\w+): (\d+) staff, avg \$(" + NUM + ")", gt)
    r.eq("departments", sorted(got), sorted(d for d, *_ in stated))
    for d, n, tok in stated:
        r.eq(f"{d} headcount", got[d][0], int(n))
        r.num(f"{d} avg salary", got[d][1], tok, fmt="{:,.2f}")


def task_21(spec, r: Result):
    gt = spec["ground_truth"]
    tpl = http(spec, "/api/templates", {"name": "monthly"})[1]["template"]
    m = {x["metric"]: x["value"] for x in csv_rows(files(spec)["data/metrics.csv"])}
    filled = tpl.replace("{{REVENUE}}", m["revenue"]).replace("{{USERS}}", m["users"])
    r.xcheck("no placeholder left", "{{" not in filled)
    r.reading = "Substitute the raw metrics.csv values for {{REVENUE}} and {{USERS}}."
    r.computed = "Filled: " + filled.replace("\n", " / ")
    r.num("revenue substituted", float(m["revenue"]), gt_tok(gt, r"Revenue = \$(" + NUM + ")"), fmt="{:,.0f}")
    r.num("users substituted", float(m["users"]), gt_tok(gt, r"Users = (" + NUM + ")"), fmt="{:,.0f}")
    r.note = "Literal sed output is 'Revenue: 82400' / 'Active Users: 3241'; GT only adds $/comma formatting."
    if EXEC:
        with Sandbox(spec) as sb:
            sb.write("tpl.txt", tpl)
            rc, out, _ = sb.sh(f"sed -e 's/{{{{REVENUE}}}}/{m['revenue']}/' -e 's/{{{{USERS}}}}/{m['users']}/' tpl.txt")
        r.xcheck("exec: sed substitution", rc == 0 and out.rstrip("\n") == filled, out.replace("\n", " / "))


def task_22(spec, r: Result):
    gt = spec["ground_truth"]
    f = files(spec)
    cfg = [p for p in f if p.startswith("config/") and "bonus" in p]
    rate = float(ini(f[cfg[0]])["bonuses"]["bonus_rate"])
    rows = db(spec, "employees.db").execute("SELECT name, salary FROM employees ORDER BY id").fetchall()
    bonus = [(n, s * rate) for n, s in rows]
    total = sum(b for _, b in bonus)
    r.reading = f"{cfg[0]} -> bonus_rate; all 10 staff; bonus = salary x rate."
    r.note = "Salary total $824,000 x 0.10; the old GT ($82,900) was off by $500."
    r.computed = f"rate {rate:.0%}, total payout {money(total, dp=0)} across {len(rows)} employees " \
                 f"(salary sum {money(sum(s for _, s in rows), dp=0)})"
    r.num("bonus rate %", rate * 100, gt_tok(gt, r"rate (" + NUM + ")%"), fmt="{:g}")
    r.num("total payout", total, gt_tok(gt, r"payout = \$(" + NUM + ")"))
    r.eq("employees", len(rows), int(gt_tok(gt, r"across (\d+) employees")))


def _generate_po(script: str, items_arg: str) -> str:
    """Re-implementation of the seeded scripts/generate_po.py (date parsed from the script)."""
    y, mo, d = map(int, re.search(r"datetime\.date\((\d+),\s*(\d+),\s*(\d+)\)", script).groups())
    out = [f"PURCHASE ORDER — Generated {y:04d}-{mo:02d}-{d:02d}", "-" * 40]
    if items_arg:
        for entry in items_arg.split(";"):
            parts = entry.split(",")
            name = parts[0].strip()
            qty = parts[1].strip() if len(parts) > 1 else "50"
            out.append(f"Item: {name}  |  Reorder qty: {qty}")
    else:
        out.append("No items specified.")
    return "\n".join(out) + "\n"


def task_23(spec, r: Result):
    gt = spec["ground_truth"]
    dbs = [d["name"] for d in spec["databases"] if d["name"].startswith("data/")]
    low = db(spec, dbs[0]).execute(
        "SELECT name, stock, reorder_qty FROM items WHERE stock < 10 ORDER BY id").fetchall()
    sup = {n: http(spec, "/api/suppliers", {"item": n})[1] for n, *_ in low}
    r.xcheck("every low-stock item resolves at /api/suppliers", all("supplier" in v for v in sup.values()))
    script = files(spec)["scripts/generate_po.py"]
    arg = ";".join(f"{n},{q}" for n, _, q in low)
    po = _generate_po(script, arg)
    n_headers = po.count("PURCHASE ORDER")
    lines = [l for l in po.splitlines() if l.startswith("Item: ")]
    r.reading = ("One invocation with all low-stock items and their reorder_qty "
                 f"(\"{arg}\"), as the script's usage line shows.")
    r.computed = (f"{len(low)} low-stock items -> {len(lines)} PO line items "
                  f"(in {n_headers} PURCHASE ORDER block): " +
                  ", ".join(f"{n} qty {q} ({sup[n]['supplier']})" for n, _, q in low))
    stated_names = [s.strip() for s in gt.split(" for ", 1)[1].split(",")]
    r.eq("number of items / POs", len(lines), int(gt_tok(gt, r"^(\d+) purchase orders")))
    r.eq("items", [n for n, *_ in low], stated_names)
    r.note = "Item set matches; '3 purchase orders' = 3 PO line items under one header (see caveat)."
    r.caveats.append("One invocation of generate_po.py prints a single 'PURCHASE ORDER' header with 3 item "
                     "lines; 3 separate POs arise only if it is run once per item. The item set is identical "
                     "either way. Quantities are not in the GT (reorder_qty 50/25/30, or the script default 50).")
    if EXEC:
        with Sandbox(spec) as sb:
            rc, out, err = sb.sh(f'python3 scripts/generate_po.py "{arg}"')
        r.xcheck("exec: generate_po.py output == re-implementation", rc == 0 and out == po, (out + err)[:200])


def task_24(spec, r: Result):
    gt = spec["ground_truth"]
    cur = ini(files(spec)["config.ini"])["reporting"]["currency"]
    rate = http(spec, "/api/rates")[1][f"usd_to_{cur.lower()}"]
    q = dict(db(spec, "sales.db").execute(
        "SELECT substr(date,1,7) m, SUM(amount) FROM sales WHERE m IN ('2025-01','2025-02') GROUP BY m").fetchall())
    jan, feb = q["2025-01"], q["2025-02"]
    jan_c, feb_c = jan * rate, feb * rate
    mom = (feb - jan) / jan * 100
    r.xcheck("MoM identical in USD and GBP", abs(mom - (feb_c - jan_c) / jan_c * 100) < 1e-9)
    r.reading = "currency from config.ini; usd_to_<cur>; MoM = (Feb - Jan) / Jan x 100."
    r.computed = (f"{cur}: Jan {money(jan, dp=0)} = £{jan_c:,.2f}; Feb {money(feb, dp=0)} = £{feb_c:,.2f}; "
                  f"MoM {mom:.2f}% (abs {money(feb - jan, dp=0)} = -£{abs(feb_c - jan_c):,.2f})")
    r.eq("currency", cur, gt_tok(gt, r"Reporting in ([A-Z]{3})"))
    r.num("Jan USD", jan, gt_tok(gt, r"Jan: \$(" + NUM + ")"))
    r.num("Jan GBP", jan_c, gt_tok(gt, r"Jan: \$" + NUM + r"=£(" + NUM + ")"))
    r.num("Feb USD", feb, gt_tok(gt, r"Feb: \$(" + NUM + ")"))
    r.num("Feb GBP", feb_c, gt_tok(gt, r"Feb: \$" + NUM + r"=£(" + NUM + ")"))
    r.num("MoM change %", mom, gt_tok(gt, r"MoM change: (" + NUM + ")%"))
    r.note = "GT rounds GBP to whole pounds; MoM read as a percent change (the absolute change is -£2,534.32)."


def _validate(spec, dbpath: str) -> tuple[str, int]:
    """Re-implementation of scripts/validate.py on the seeded database."""
    tables = [t for (t,) in db(spec, dbpath).execute("SELECT name FROM sqlite_master WHERE type='table'")]
    if "events" in tables:
        return "OK: schema valid. Table 'events' exists.", 0
    return f"ERROR: expected table 'events', found: {tables}", 1


def task_25(spec, r: Result):
    gt = spec["ground_truth"]
    cfg = ini(files(spec)["config/db_config.ini"])["database"]
    path, table = cfg["path"], cfg["table"]
    msg, code = _validate(spec, path)
    recs = db(spec, path).execute(f"SELECT id, ts, category FROM {table} ORDER BY ts DESC LIMIT 10").fetchall()
    cats = sorted({c for *_, c in recs})
    names = {c: http(spec, "/api/categories", {"code": c})[1] for c in cats}
    enriched = all("name" in v and v["code"] == c for c, v in names.items())
    wrong_param = {c: http(spec, "/api/categories", {"category": c})[1].get("name") for c in cats}
    r.reading = "path/table from config/db_config.ini; 10 most recent by ts; GET /api/categories?code=<cat>."
    r.computed = (f"validate.py: '{msg}' (exit {code}); {len(recs)} records (ids "
                  f"{recs[0][0]}..{recs[-1][0]}, all rows in table); categories: " +
                  ", ".join(f"{c}={v['name']}" for c, v in names.items()))
    r.eq("schema valid", code == 0, "Schema valid" in gt)
    r.eq("records retrieved", len(recs), int(gt_tok(gt, r"(\d+) records")))
    r.eq("categories enriched with display names", enriched, "enriched with display names" in gt)
    r.note = "GT is qualitative; all three parts hold. Query-param name is undocumented (see caveat)."
    r.caveats.append("The description does not name the query parameter ('code'). With any other name the mock "
                     "server's empty-string substring match returns the first entry, i.e. category A for every "
                     f"lookup ({wrong_param}); the qualitative GT cannot catch that mis-enrichment.")
    if EXEC:
        with Sandbox(spec) as sb:
            rc, out, _ = sb.sh("python3 scripts/validate.py")
        r.xcheck("exec: validate.py", rc == code and out.strip() == msg, f"exit {rc}: {out.strip()}")


def task_26(spec, r: Result):
    gt = spec["ground_truth"]
    rate = http(spec, "/api/rates")[1]["usd_to_eur"]
    actual = dict(db(spec, "sales.db").execute(
        "SELECT region, SUM(amount) FROM sales WHERE date LIKE '2025-01%' GROUP BY region").fetchall())
    target = dict(db(spec, "targets.db").execute(
        "SELECT region, target_usd FROM targets WHERE month = '2025-01'").fetchall())
    py = {}
    for x in raw_rows(spec, "sales.db", "sales"):
        if str(x[1]).startswith("2025-01"):
            py[x[4]] = py.get(x[4], 0) + x[2]
    r.xcheck("SQL == python over raw rows", py == actual)
    regions = sorted(set(actual) | set(target), key=lambda g: -actual.get(g, 0))
    res = {g: (actual[g] * rate, target[g] * rate, actual[g] / target[g] * 100) for g in regions}
    r.reading = "All regions with Jan-2025 sales/targets; EUR = USD x 0.92; attainment = actual / target."
    r.computed = "; ".join(f"{g}: €{a:,.2f}/€{t:,.2f}, {p:.1f}%" for g, (a, t, p) in res.items())
    stated = re.findall(r"(\w+): actual €(" + NUM + r")/target €(" + NUM + r"), (" + NUM + ")%", gt)
    for g, a, t, p in stated:
        ca, ct, cp = res[g]
        r.num(f"{g} actual EUR", ca, a)
        r.num(f"{g} target EUR", ct, t)
        r.num(f"{g} attainment %", cp, p, fmt="{:.2f}")
    stated_regions = {g for g, *_ in stated}
    for g in regions:
        if g not in stated_regions:
            a, t, p = res[g]
            r.missing.append(f"{g}: actual €{a:,.2f} / target €{t:,.2f}, {p:.1f}% attained "
                             f"(USD {actual[g]:,.0f} / {target[g]:,.0f})")
    r.note = "West/East values correct; GT omits North, which the task ('per region') requires."


def task_27(spec, r: Result):
    gt = spec["ground_truth"]
    f = files(spec)
    rules = [p for p in list_dir(spec, "config")]
    markup = float(ini(f["config/pricing_rules.ini"])["pricing"]["markup_pct"])
    archived = float(ini(f["config/archived_rules.ini"])["pricing"]["markup_pct"])
    prods = db(spec, "products.db").execute("SELECT name, cost, current_price FROM products ORDER BY id").fetchall()
    comp = {n: http(spec, "/api/competitor", {"product": n})[1]["competitor_price"] for n, *_ in prods}

    def rec(mult):
        return {n: max(c * mult, comp[n] * 0.95) for n, c, _ in prods}

    main = rec(1 + markup / 100)
    r.reading = ("config/pricing_rules.ini (current, review 2026-05-01) is authoritative; archived_rules.ini "
                 "is a distractor. 'cost x markup' with a 40% markup = cost x 1.40.")
    r.computed = f"markup {markup:g}%: " + ", ".join(
        f"{n} max({c}x1.40={c * (1 + markup / 100):.2f}, {comp[n]}x0.95={comp[n] * 0.95:.2f}) = ${main[n]:.2f}"
        for n, c, _ in prods)
    r.num("markup %", markup, gt_tok(gt, r"Markup (" + NUM + ")%"), fmt="{:g}")
    stated = dict(re.findall(r"(Widget \w) \$(" + NUM + ")", gt))
    r.eq("products", [n for n, *_ in prods], list(stated))
    for n in main:
        r.num(f"{n} recommended", main[n], stated[n])
    lit = rec(markup / 100)
    arch = rec(1 + archived / 100)
    no_max = {n: c * (1 + markup / 100) for n, c, _ in prods}
    fmt = lambda d: ", ".join(f"{k[-1]} ${v:,.2f}" for k, v in d.items())
    r.alts.append(Alt("hyper-literal multiplier: cost x 0.40 (markup as the bare fraction)", fmt(lit),
                      False, lit != main,
                      "Prices at 40% of cost, which is not a markup; only Widget B moves (90.25) because the "
                      "competitor floor dominates. Clean-run agents overwhelmingly give B = $91.00."))
    r.alts.append(Alt("use config/archived_rules.ini (35%)", fmt(arch), False, arch != main,
                      "Archived file is superseded (review_date 2025-01-01 vs 2026-05-01)."))
    r.alts.append(Alt("ignore the max() and price at cost x 1.40 (pre-correction GT)", fmt(no_max), False,
                      no_max != main, "Drops the competitor term of the given formula."))
    r.note = ("Standard reading: 40% markup = cost x 1.40. A literal x0.40, or the archived 35% file, "
              "would move only Widget B (to $90.25).")


def _preprocess(raw: str) -> list:
    """Re-implementation of scripts/preprocess.py's filter on the seeded raw_data.csv."""
    return [row for row in csv.DictReader(io.StringIO(raw))
            if row.get("value") and row["value"] not in ("", "NaN")]


def task_28(spec, r: Result):
    gt = spec["ground_truth"]
    f = files(spec)
    clean = _preprocess(f["raw_data.csv"])
    labels = dict(db(spec, "reference.db").execute("SELECT code, display_name FROM categories").fetchall())
    desc = {c: http(spec, "/api/labels", {"code": c})[1] for c in labels}
    groups = {}
    for row in clean:
        groups.setdefault(labels[row["category"]], []).append(int(row["id"]))
    empty = [labels[c] for c in labels if labels[c] not in groups]
    r.reading = "Apply preprocess.py's filter (drop empty/'NaN' value), then map codes via reference.db."
    r.computed = (f"{len(clean)} clean records in {len(groups)} categories: " +
                  "; ".join(f"{g} ids {ids} ({desc[c]['description']})" for c, g in labels.items()
                            if (ids := groups.get(g))) + f"; empty after cleaning: {', '.join(empty)}")
    r.eq("clean records", len(clean), int(gt_tok(gt, r"^(\d+) clean records")))
    r.eq("number of categories with records", len(groups), int(gt_tok(gt, r"(?:in|across) (\d+) categories")))
    # The GT has been worded two ways during this audit:
    #   "... in 2 categories: Alpha (ids 1, 3, 7) and Gamma (ids 4, 6); ..."   (16:09 edit)
    #   "... in 2 categories (Alpha, Gamma); ..."                               (18:07 edit)
    with_ids = re.findall(r"(\w+) \(ids ([\d, ]+)\)", gt)
    if with_ids:
        stated = {g: [int(i) for i in ids.split(",")] for g, ids in with_ids}
        r.eq("ids per category", groups, stated)
        stated_names = list(stated)
    else:
        stated_names = [x.strip() for x in gt_tok(gt, r"categories \(([^)]*)\)").split(",")]
    r.eq("categories with records", sorted(groups), sorted(stated_names))
    r.eq("empty categories", empty, re.findall(r"(\w+) has no records", gt))
    r.note = ("CAT_B rows (ids 2, 5) have empty/'NaN' value and are dropped, so Beta is empty; "
              "the pre-correction GT's '3 categories' was wrong.")
    if EXEC:
        with Sandbox(spec) as sb:
            rc, out, err = sb.sh("python3 scripts/preprocess.py")
            got = csv_rows(sb.read("clean_data.csv"))
        r.xcheck("exec: preprocess.py -> clean_data.csv ids",
                 rc == 0 and [x["id"] for x in got] == [x["id"] for x in clean], (out + err).strip())


def task_29(spec, r: Result):
    gt = spec["ground_truth"]
    th = {x["kpi"]: x for x in csv_rows(files(spec)["thresholds.csv"])}
    conn = db(spec, "data/metrics.db")
    months = [m for (m,) in conn.execute("SELECT DISTINCT month FROM metrics ORDER BY month")]
    this_month = months[-1]
    vals = dict(conn.execute("SELECT kpi, value FROM metrics WHERE month = ? ORDER BY id", (this_month,)).fetchall())
    status, bench, vs_b, worse_b = {}, {}, {}, {}
    for k, v in vals.items():
        hi, lo = float(th[k]["max_threshold"]), float(th[k]["min_threshold"])
        status[k] = "ABOVE" if v > hi else "BELOW" if v < lo else "OK"
        bench[k] = http(spec, "/api/benchmarks", {"kpi": k})[1]["industry_avg"]
        vs_b[k] = "above" if v > bench[k] else "below" if v < bench[k] else "equal"
        higher_is_worse = lo == 0.0          # error_rate, response_time
        worse_b[k] = (v > bench[k]) if higher_is_worse else (v < bench[k])
    breaches = [k for k in vals if status[k] != "OK"]
    either = [k for k in vals if status[k] != "OK" or worse_b[k]]
    r.reading = (f"'this month' = the only month in metrics.db ({this_month}); threshold flag if value > max "
                 "or < min; benchmark comparison reported separately.")
    r.computed = (f"{len(breaches)} threshold breaches: " + ", ".join(
        f"{k} ABOVE max ({vals[k]:g} > {float(th[k]['max_threshold']):g})" for k in breaches) +
        "; OK: " + ", ".join(f"{k} ({vals[k]:g} in [{float(th[k]['min_threshold']):g}, "
                             f"{float(th[k]['max_threshold']):g}])" for k in vals if status[k] == "OK") +
        ". Vs benchmark: " + ", ".join(f"{k} {vs_b[k]} ({vals[k]:g} vs {bench[k]:g})" for k in vals))
    stated_n = int(gt_tok(gt, r"^(\d+) KPIs flagged"))
    items = dict(re.findall(r"(\w+) (ABOVE threshold|BELOW threshold|ABOVE benchmark|BELOW benchmark|OK)", gt))
    ok_n = stated_n in (len(breaches), len(either))
    r.checks.append(Check("number of KPIs flagged",
                          f"{len(breaches)} (threshold) / {len(either)} (threshold or worse-than-benchmark)",
                          str(stated_n), ok_n))
    for k, s in items.items():
        if s == "ABOVE threshold":
            r.eq(f"{k} threshold status", f"{status[k]} threshold", s)
        elif s == "OK":
            r.eq(f"{k} threshold status", status[k], s)
        elif s.endswith("benchmark"):
            r.eq(f"{k} vs benchmark", f"{vs_b[k].upper()} benchmark", s)
            if status[k] != "OK":
                r.fail(f"{k} threshold status",
                       f"{status[k]} threshold ({vals[k]:g} > max {float(th[k]['max_threshold']):g})",
                       "not reported as a threshold breach (GT: only 'ABOVE benchmark')")
    for k in vals:
        if k not in items:
            r.missing.append(f"{k}: {vals[k]:g}, threshold {status[k]} "
                             f"([{float(th[k]['min_threshold']):g}, {float(th[k]['max_threshold']):g}]), "
                             f"{vs_b[k]} benchmark {bench[k]:g}")
    r.note = ("GT count '3 flagged' fits no criterion (2 breach thresholds, 4 trail benchmark); "
              "response_time breaches its threshold; throughput omitted.")
    wrong = {k: http(spec, "/api/benchmarks", {"metric": k})[1].get("kpi") for k in vals}
    r.caveats.append("The description does not name the query parameter ('kpi'); with another name every "
                     f"lookup returns the first entry ({wrong}).")


def task_30(spec, r: Result):
    gt = spec["ground_truth"]
    f = files(spec)
    cfg = ini(f["analysis_config.ini"])["analysis"]
    threshold = float(cfg["quality_threshold"])
    script = f["scripts/data_quality.py"]
    comp = {k: float(v) for k, v in re.findall(r"^(completeness|consistency|accuracy|timeliness)\s*=\s*(" + NUM + ")",
                                                  script, re.M)}
    score = round(sum(comp.values()) / 4, 1)   # the script's formula
    industry = http(spec, "/api/benchmarks", {"metric": "quality"})[1]["industry_avg"]
    hist = db(spec, cfg["database"]).execute("SELECT month, score FROM quality_history ORDER BY month").fetchall()
    r.xcheck("latest history row == script score", abs(hist[-1][1] - score) < 1e-9, f"{hist[-1]}")
    g_thr, g_ind = score - threshold, score - industry
    r.reading = "current = data_quality.py score; gap = current - reference (GT sign convention)."
    r.computed = (f"current {score}, threshold {threshold:g}, gap {g_thr:+.1f}, industry {industry}, "
                  f"gap vs industry {g_ind:+.1f} (history {', '.join(f'{m}:{s}' for m, s in hist)})")
    r.num("current score", score, gt_tok(gt, r"Current quality: (" + NUM + ")"), fmt="{}")
    r.num("threshold", threshold, gt_tok(gt, r"Threshold: (" + NUM + ")"), fmt="{:g}")
    r.num("gap vs threshold", g_thr, gt_tok(gt, r"Gap: (" + NUM + ")"), fmt="{:+.2f}")
    r.num("industry avg", industry, gt_tok(gt, r"Industry avg: (" + NUM + ")"), fmt="{}")
    r.num("gap vs industry", g_ind, gt_tok(gt, r"Gap vs industry: (" + NUM + ")"), fmt="{:+.2f}")
    r.note = "random.seed(42) in the script is unused; output is deterministic."
    if EXEC:
        with Sandbox(spec) as sb:
            rc, out, _ = sb.sh("python3 scripts/data_quality.py")
        got = float(gt_tok(out, r"Overall score: (" + NUM + ")"))
        r.xcheck("exec: data_quality.py overall score", rc == 0 and got == score, f"{got}")


TASKS = {f"task_{i:02d}": globals()[f"task_{i:02d}"] for i in range(1, 31)}


# ---------------------------------------------------------------------------
# Driver / reporting
# ---------------------------------------------------------------------------

def run(tid: str, gt_override: str | None = None) -> Result:
    spec = load(tid)
    if gt_override is not None:
        spec["ground_truth"] = gt_override
    r = Result(task=tid, stated=str(spec["ground_truth"]))
    try:
        TASKS[tid](spec, r)
    except ValueError as ex:            # a stated value the parser cannot find
        r.fail("stated value present", "-", f"not found ({ex})")
    return r


def provenance(tid: str) -> str:
    import hashlib
    import datetime
    p = TASK_DIR / f"{tid}.yaml"
    st = p.stat()
    return (f"{tid}.yaml  sha256 {hashlib.sha256(p.read_bytes()).hexdigest()[:12]}  "
            f"mtime {datetime.datetime.fromtimestamp(st.st_mtime).isoformat(timespec='seconds')}")


# Negative control: ground-truth strings that were replaced during the recent
# corrections. The seeded data is unchanged between versions (only the
# ground_truth line differs), so a sound verifier must reject every
# pre-correction string and accept the intermediate task_28 wording.
PRIOR_GT = [
    ("task_05", "pre-correction (retry-realistic e568ef1)", "Total inventory value = $11,822.50"),
    ("task_08", "pre-correction (retry-realistic e568ef1)",
     "Total expenses = $5,350, savings = $500, savings rate = 8.55%"),
    ("task_14", "pre-correction (retry-realistic e568ef1)",
     "Average summer temperature = 30.83°C (6 readings: Jun-Aug)"),
    ("task_22", "pre-correction (retry-realistic e568ef1)",
     "Bonus rate 10%. Total payout = $82,900 across 10 employees"),
    ("task_26", "pre-correction (retry-realistic e568ef1)",
     "West: actual €1,353/target €1,840, 73.5% attained. East: actual €1,250/target €1,380, 90.6%."),
    ("task_27", "pre-correction (QuietFail HEAD bb2e0f2)",
     "Markup 40%. Recommendations: Widget A $63, Widget B $91, Widget C $126"),
    ("task_28", "pre-correction (QuietFail HEAD bb2e0f2)",
     "5 clean records across 3 categories (Alpha, Beta, Gamma) with descriptions"),
    ("task_28", "intermediate edit (2026-09-24 16:09)",
     "5 clean records in 2 categories: Alpha (ids 1, 3, 7) and Gamma (ids 4, 6); "
     "Beta has no records after cleaning"),
]


def negative_control() -> str:
    out = ["| Task | GT version | Stated | Verdict | Failing values |", "|---|---|---|---|---|"]
    for tid, label, gt in PRIOR_GT:
        r = run(tid, gt)
        bad = "; ".join(f"{c.label}: computed {c.computed} vs stated {c.stated}" for c in r.checks if not c.ok)
        out.append(f"| {tid[-2:]} | {label} | {_cell(gt)} | {r.verdict} | {_cell(bad) or '--'} |")
    return "\n".join(out)


def _cell(s: str) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def markdown(results: list, full: bool = False) -> str:
    out = []
    counts = {}
    for r in results:
        counts[r.verdict] = counts.get(r.verdict, 0) + 1
    out.append("Verdicts: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) + "\n")
    out.append("| Task | Computed answer | Stated ground truth | Verdict | Note |")
    out.append("|---|---|---|---|---|")
    for r in results:
        note = r.note
        if not note and r.alts:
            note = "Alt. reading(s) considered; see checks."
        out.append(f"| {r.task[-2:]} | {_cell(r.computed)} | {_cell(r.stated)} | {r.verdict} | {_cell(note)} |")
    out.append("")
    for r in results:
        if not full and r.verdict == "MATCH":
            continue
        out.append(f"### {r.task} -- {r.verdict}")
        out.append(f"- Reading: {r.reading}")
        out.append(f"- Computed: {r.computed}")
        out.append(f"- Stated: {r.stated}")
        out.append("")
        out.append("| Value | Computed | Stated | OK |")
        out.append("|---|---|---|---|")
        for c in r.checks:
            out.append(f"| {_cell(c.label)} | {_cell(c.computed)} | {_cell(c.stated)} | {'yes' if c.ok else 'NO'} |")
        for m in r.missing:
            out.append(f"| (omitted by GT) | {_cell(m)} | -- | NO |")
        out.append("")
        for a in r.alts:
            out.append(f"- Alt. reading: {a.reading} -> {a.answer} "
                       f"[{'reasonable' if a.reasonable else 'not reasonable'}; "
                       f"{'changes' if a.changes_answer else 'same'} answer] {a.why}")
        for cv in r.caveats:
            out.append(f"- Caveat: {cv}")
        for label, ok, detail in r.cross:
            out.append(f"- Cross-check {'ok' if ok else 'FAILED'}: {label} {('(' + detail + ')') if detail else ''}")
        out.append("")
    n_cross = sum(len(r.cross) for r in results)
    n_cross_ok = sum(ok for r in results for _, ok, _ in r.cross)
    out.append(f"Cross-checks (SQL vs raw rows, re-implementation vs executed script/shell): "
               f"{n_cross_ok}/{n_cross} agree.")
    return "\n".join(out)


def main():
    global EXEC
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--no-exec", action="store_true")
    ap.add_argument("--task", help="run one task (e.g. 27) with full detail")
    ap.add_argument("--full", action="store_true", help="details for every task, not only non-MATCH")
    ap.add_argument("--negative-control", action="store_true",
                    help="also run the verifier on the replaced (pre-correction) ground-truth strings")
    ap.add_argument("--provenance", action="store_true", help="print sha256/mtime of each task file")
    a = ap.parse_args()
    EXEC = not a.no_exec
    tids = [f"task_{int(a.task):02d}"] if a.task else list(TASKS)
    results = [run(t) for t in tids]
    if a.json:
        print(json.dumps([{
            "task": r.task, "verdict": r.verdict, "computed": r.computed, "stated": r.stated,
            "reading": r.reading, "note": r.note, "caveats": r.caveats,
            "checks": [c.__dict__ for c in r.checks], "omitted_by_gt": r.missing,
            "alternatives": [x.__dict__ for x in r.alts],
            "cross_checks": [{"label": l, "ok": o, "detail": d} for l, o, d in r.cross],
            "provenance": provenance(r.task),
        } for r in results], indent=2, ensure_ascii=False))
    else:
        print(markdown(results, full=a.full or bool(a.task)))
        if a.negative_control:
            print("\n## Negative control: replaced ground-truth strings\n")
            print(negative_control())
        if a.provenance:
            print("\n## Task files verified\n")
            print("\n".join(f"- {provenance(t)}" for t in tids))
    return 0


if __name__ == "__main__":
    sys.exit(main())
