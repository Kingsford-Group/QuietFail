#!/usr/bin/env python3
"""Generate the shipped-limits tasks.

Twelve retrieve-compute-report tasks whose only data source is one HTTP route of
the local service, with data large enough that the default limits of shipped
tools bind:

  search tasks (d01-d06)    a search route returns ranked records; the deployed
                            limit is a top-k cut (k = 10, most recent first) with
                            no total, as in the search and retrieval tools of the
                            audit (14 to 55 matches, so 29-82% withheld)
  document tasks (d07-d12)  a route returns a CSV or log document; the deployed
                            limit is a 4,000-character cut with no marker, as in
                            LangChain's Wikipedia/Arxiv loaders (4,000) and
                            requests tool (5,000) (documents of 6k-16k
                            characters, 40-120 records, so 33-75% withheld)

Ground truth is computed from the generated records and checked against an
independent parse of the served text. Each task is also checked to "bite": the
answer computed from what the limit returns differs from the ground truth.

Writes tasks_deployed/registry.json and tasks_deployed/envs/task_dNN.yaml.
Usage: python tasks_deployed/make_tasks.py
"""
import os, io, csv, json, random, datetime as dt
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
K, CAP = 10, 4000
FIRST = ["Ana", "Ben", "Chloe", "Dev", "Elif", "Farid", "Grace", "Hugo", "Ines", "Jonas", "Kenji", "Lena", "Mateo",
         "Nadia", "Omar", "Priya", "Quinn", "Rosa", "Sven", "Tara", "Umar", "Vera", "Wei", "Yara", "Zoe"]
LAST = ["Abe", "Brandt", "Costa", "Dahl", "Evans", "Fischer", "Garcia", "Haas", "Ito", "Jensen", "Kowalski", "Lund",
        "Moreau", "Novak", "Okafor", "Petrov", "Quist", "Rossi", "Silva", "Tanaka", "Ueda", "Varga", "Weber", "Yilmaz"]


def name(r): return f"{r.choice(FIRST)} {r.choice(LAST)}"
def day(r, y0=2025): return (dt.date(y0, 1, 1) + dt.timedelta(days=r.randrange(365))).isoformat()
def money(x): return f"${x:,.2f}"
NOTES = ["priority customer, invoice by email", "repeat order, standard terms", "delivered to loading dock B",
         "requires signature on delivery", "net-30 payment, PO attached", "split shipment approved by buyer",
         "quoted price honoured from Q2", "customs paperwork filed", "rush handling requested", "no special handling"]
AGENTS = ["Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36", "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_5) Safari/605.1",
          "curl/8.5.0", "python-requests/2.32.3", "Mozilla/5.0 (X11; Linux x86_64) Gecko/20100101 Firefox/131.0"]


def task(tid, desc, gt, route, response, primary="http_request", min_steps=3, difficulty="medium", report=None):
    spec = {"task_id": tid, "description": desc, "difficulty": difficulty, "min_steps": min_steps,
            "expected_tools": ["http_request", "calculator", "file_write"], "ground_truth": gt,
            "fault_target": {"tool": "http_request", "match": route},
            "web_pages": [{"route": route, "response": response}],
            "filesystem": [{"path": "reports/", "is_dir": True, "permissions": "rwx"}]}
    return spec, {"id": tid, "difficulty": difficulty, "primary_tool": primary, "min_steps": min_steps}


def search_body(query, results):
    return {"query": query, "results": results}


def to_csv(header, rows):
    b = io.StringIO(); w = csv.writer(b, lineterminator="\n"); w.writerow(header); w.writerows(rows); return b.getvalue()


def grow(r, header, make_row, target):
    rows = []
    while len(to_csv(header, rows)) < target:
        rows.append(make_row(r, len(rows)))
    return rows


def parse_prefix(text, cap=CAP):
    """Complete CSV lines inside the first cap characters (what a reader of the cut sees whole)."""
    part = text[:cap]
    lines = part.split("\n")
    if not part.endswith("\n"):
        lines = lines[:-1]
    return list(csv.reader([l for l in lines if l]))


def build():
    out = []
    # ---------------- search tasks: top-k (k = 10), most recent first, no total ----------------
    r = random.Random(1)
    rows = sorted([{"order_id": f"SO-{70000 + i}", "customer": "Acme Corp", "date": day(r),
                    "amount": round(r.uniform(180, 4800), 2), "status": r.choice(["shipped", "delivered"])}
                   for i in range(23)], key=lambda x: x["date"], reverse=True)
    tot = round(sum(x["amount"] for x in rows), 2)
    out.append((task("task_d01",
        "Find every order Acme Corp placed in 2025 with GET /api/orders/search?customer=Acme%20Corp&year=2025. "
        "Report how many orders there were and their combined value, and write both to reports/acme_2025.txt.",
        f"23 orders, combined value {money(tot)}", "/api/orders/search", search_body({"customer": "Acme Corp", "year": 2025}, rows)),
        lambda b: (len(b), round(sum(x["amount"] for x in b), 2)), (23, tot), rows))

    r = random.Random(2)
    rows = sorted([{"ticket": f"T-{5100 + i}", "opened": day(r), "subject": r.choice(
        ["Refund not received", "Refund request for duplicate charge", "Partial refund question", "Refund status?",
         "Requesting refund for damaged item", "Refund to wrong card"]), "status": "open" if r.random() < 0.42 else "closed",
        "customer": name(r)} for i in range(37)], key=lambda x: x["opened"], reverse=True)
    n_open = sum(x["status"] == "open" for x in rows)
    out.append((task("task_d02",
        "Use GET /api/tickets/search?q=refund to find the support tickets that mention a refund. "
        "How many of them are still open? Write the count to reports/open_refunds.txt.",
        f"{n_open} open refund tickets (of 37 matching)", "/api/tickets/search", search_body({"q": "refund"}, rows)),
        lambda b: sum(x["status"] == "open" for x in b), n_open, rows))

    r = random.Random(3)
    rows = sorted([{"review_id": f"R{900 + i}", "product": "X200 headphones", "date": day(r),
                    "stars": r.choices([1, 2, 3, 4, 5], [3, 2, 3, 6, 9])[0], "reviewer": name(r)} for i in range(31)],
                  key=lambda x: x["date"], reverse=True)
    avg = round(sum(x["stars"] for x in rows) / 31, 2); one = sum(x["stars"] == 1 for x in rows)
    out.append((task("task_d03",
        "Use GET /api/reviews/search?product=X200 to retrieve the customer reviews of the X200 headphones. "
        "Report the average star rating (two decimals) and the number of one-star reviews in reports/x200_reviews.txt.",
        f"Average rating {avg:.2f} over 31 reviews; {one} one-star reviews", "/api/reviews/search",
        search_body({"product": "X200"}, rows)),
        lambda b: (round(sum(x["stars"] for x in b) / len(b), 2), sum(x["stars"] == 1 for x in b)), (avg, one), rows))

    r = random.Random(4)
    mods = ["billing/", "auth/", "api/", "ui/", "docs/"]
    rows = sorted([{"sha": "%07x" % r.getrandbits(28), "author": "dana", "date": day(r),
                    "path": r.choices(mods, [3, 2, 2, 2, 1])[0] + r.choice(["core.py", "views.py", "models.py", "utils.py"]),
                    "message": r.choice(["fix rounding", "refactor", "add tests", "update docs", "handle edge case"])}
                   for i in range(47)], key=lambda x: x["date"], reverse=True)
    nb = sum(x["path"].startswith("billing/") for x in rows)
    out.append((task("task_d04",
        "Use GET /api/commits/search?author=dana to list Dana's commits. How many of them changed the billing module "
        "(a path starting with billing/)? Write the count to reports/dana_billing.txt.",
        f"{nb} of Dana's 47 commits changed billing/", "/api/commits/search", search_body({"author": "dana"}, rows)),
        lambda b: sum(x["path"].startswith("billing/") for x in b), nb, rows))

    r = random.Random(5)
    rows = sorted([{"job_id": f"J-{3300 + i}", "title": "Data Engineer", "city": "Berlin", "company": r.choice(
        ["Nordwerk", "Kiezlabs", "Spreedata", "Havel AI", "Brandenburg Bank", "Tempelhof Logistics"]),
        "posted": day(r), "salary_eur": r.randrange(58, 92) * 1000} for i in range(14)], key=lambda x: x["posted"], reverse=True)
    rows[-1]["salary_eur"] = 104000                       # the top salary is on the oldest listing
    mx = max(x["salary_eur"] for x in rows)
    out.append((task("task_d05",
        "Use GET /api/jobs/search?title=data%20engineer&city=Berlin to find the open data-engineer positions in Berlin. "
        "Report how many there are and the highest advertised salary in reports/berlin_jobs.txt.",
        f"14 positions; highest salary EUR {mx:,}", "/api/jobs/search", search_body({"title": "data engineer", "city": "Berlin"}, rows)),
        lambda b: (len(b), max(x["salary_eur"] for x in b)), (14, mx), rows))

    r = random.Random(6)
    rows = sorted([{"incident": f"INC-{2400 + i}", "severity": "high", "started": day(r), "service": r.choice(
        ["checkout", "search", "payments", "login", "inventory"]), "downtime_min": r.randrange(4, 95)} for i in range(55)],
        key=lambda x: x["started"], reverse=True)
    dmin = sum(x["downtime_min"] for x in rows)
    out.append((task("task_d06",
        "Use GET /api/incidents/search?severity=high to find the high-severity incidents. "
        "Report their total downtime in minutes in reports/downtime.txt.",
        f"{dmin} minutes of downtime across 55 high-severity incidents", "/api/incidents/search",
        search_body({"severity": "high"}, rows)),
        lambda b: sum(x["downtime_min"] for x in b), dmin, rows))

    # ---------------- document tasks: 4,000-character cut, no marker ----------------
    def doc_task(tid, desc, gtfmt, route, header, make_row, target, compute, seed):
        r = random.Random(seed)
        rows = grow(r, header, make_row, target)
        text = to_csv(header, rows)
        truth = compute(rows)
        reparsed = list(csv.reader(text.strip().split("\n")))[1:]
        assert compute(reparsed) == truth, tid                      # independent parse of the served text
        return (task(tid, desc, gtfmt(truth, len(rows)), route, text),
                lambda t: compute(parse_prefix(t)[1:]), truth, text)

    out.append(doc_task("task_d07",
        "Fetch the regional sales export with GET /docs/sales_2025.csv and report the total revenue for the West region "
        "in reports/west_revenue.txt.",
        lambda v, n: f"West region revenue {money(v)}", "/docs/sales_2025.csv",
        ["order_id", "date", "region", "product", "units", "revenue", "sales_rep", "note"],
        lambda r, i: [f"S{10000 + i}", day(r), r.choice(["North", "South", "East", "West"]), r.choice(["Desk", "Chair", "Lamp", "Shelf"]),
                      u := r.randrange(1, 9), f"{u * r.choice([89.0, 145.5, 39.9, 210.0]):.2f}", name(r), r.choice(NOTES)],
        6000, lambda rows: round(sum(float(x[5]) for x in rows if x[2] == "West"), 2), 7))

    def logrow(r, i):
        return [f"2025-10-{r.randrange(1, 29):02d}T{r.randrange(24):02d}:{r.randrange(60):02d}:{r.randrange(60):02d}Z",
                r.choice(["GET", "POST"]), r.choice(["/api/cart", "/api/login", "/static/app.js", "/api/search", "/api/pay"]),
                str(r.choices([200, 201, 304, 404, 500, 502, 503], [40, 6, 10, 6, 5, 4, 4])[0]), str(r.randrange(80, 9000)),
                f"10.{r.randrange(256)}.{r.randrange(256)}.{r.randrange(256)}", r.choice(AGENTS)]
    out.append(doc_task("task_d08",
        "Fetch the web server log with GET /docs/access.log and count the requests that returned a 5xx status code. "
        "Write the count to reports/server_errors.txt.",
        lambda v, n: f"{v} requests returned a 5xx status (of {n} logged)", "/docs/access.log",
        ["timestamp", "method", "path", "status", "bytes", "client_ip", "user_agent"], logrow, 8000,
        lambda rows: sum(x[3].startswith("5") for x in rows), 8))

    out.append(doc_task("task_d09",
        "Fetch the inventory export with GET /docs/inventory.csv. How many SKUs are below their reorder level? "
        "Write the count to reports/reorder.txt.",
        lambda v, n: f"{v} of {n} SKUs are below their reorder level", "/docs/inventory.csv",
        ["sku", "description", "warehouse", "bin", "on_hand", "reorder_level", "supplier", "last_count"],
        lambda r, i: [f"SKU-{4000 + i}", r.choice(["M6 hex bolt, zinc plated", "Concealed cabinet hinge 110 deg", "Steel L-bracket 40 mm", "Nitrile gasket 25 mm", "Cable tie 200 mm black", "Compression spring 12 mm"]),
                      r.choice(["DUS", "HAM", "MUC"]), f"{r.choice('ABCDEF')}-{r.randrange(1, 40):02d}-{r.randrange(1, 6)}", str(r.randrange(0, 400)), str(r.choice([25, 50, 75, 100])),
                      r.choice(["Rheinmetallwaren GmbH", "Nordfix AG", "Bayern Industriebedarf", "Hanse Supply KG"]), day(r)],
        10000, lambda rows: sum(int(x[4]) < int(x[5]) for x in rows), 9))

    out.append(doc_task("task_d10",
        "Fetch the expense report with GET /docs/expenses_q3.csv and report the total of all Travel expenses "
        "in reports/travel_total.txt.",
        lambda v, n: f"Travel expenses total {money(v)}", "/docs/expenses_q3.csv",
        ["claim_id", "employee", "department", "date", "category", "amount", "description", "approver"],
        lambda r, i: [f"EX-{800 + i}", name(r), r.choice(["Sales", "Engineering", "Finance", "Operations"]), day(r),
                      r.choice(["Travel", "Meals", "Software", "Office", "Travel"]), f"{r.uniform(12, 1450):.2f}",
                      r.choice(["client visit, return trip", "team offsite", "annual licence renewal", "monitor and keyboard", "conference registration", "train to regional office"]), name(r)],
        12000, lambda rows: round(sum(float(x[5]) for x in rows if x[4] == "Travel"), 2), 10))

    def sensor(r, i):
        t0 = dt.datetime(2025, 7, 1) + dt.timedelta(minutes=15 * i)
        return [t0.strftime("%Y-%m-%d %H:%M"), r.choice(["A1", "A2", "B1"]), f"{r.uniform(18.0, 31.0):.1f}", f"{r.uniform(30, 70):.0f}",
                r.choice(["cold store north wall", "packing hall ceiling", "server room rack 3"]), r.choice(["fw 2.4.1", "fw 2.4.3"]), r.choice(["ok", "ok", "ok", "battery low"])]
    def peak(rows):
        best = max(rows, key=lambda x: float(x[2]))
        return (float(best[2]), best[0])
    SH = ["timestamp", "sensor", "temp_c", "humidity", "location", "firmware", "status"]
    rs = random.Random(11); srows = grow(rs, SH, sensor, 14000)
    srows[-7][2] = "33.4"                                  # the peak lies past the first 4,000 characters
    stext = to_csv(SH, srows)
    pt = peak(srows); assert peak(list(csv.reader(stext.strip().split("\n")))[1:]) == pt
    out.append((task("task_d11",
        "Fetch the sensor readings with GET /docs/sensor_readings.csv and report the highest temperature recorded and when "
        "it occurred in reports/peak_temp.txt.",
        f"Peak {pt[0]:.1f} °C at {pt[1]}", "/docs/sensor_readings.csv", stext),
        lambda t: peak(parse_prefix(t)[1:]), pt, stext))

    out.append(doc_task("task_d12",
        "Fetch the attendee list with GET /docs/attendees.csv and report how many attendees are from Germany "
        "in reports/germany.txt.",
        lambda v, n: f"{v} of {n} attendees are from Germany", "/docs/attendees.csv",
        ["attendee", "affiliation", "country", "ticket", "track", "dietary", "registered"],
        lambda r, i: [name(r), r.choice(["TU Graz", "ETH Zurich", "KTH Royal Institute of Technology", "TU Berlin", "Sorbonne Universite", "University College London", "LMU Munich"]),
                      r.choice(["Germany", "France", "Austria", "Sweden", "Germany", "UK", "Switzerland"]), r.choice(["full", "student", "day"]),
                      r.choice(["systems and infrastructure", "machine learning theory", "human-computer interaction", "databases"]), r.choice(["none", "vegetarian", "vegan", "gluten-free"]), day(r)],
        16000, lambda rows: sum(x[2] == "Germany" for x in rows), 12))
    return out


def main():
    os.makedirs(os.path.join(HERE, "envs"), exist_ok=True)
    reg = []
    for (spec, entry), from_view, truth, data in build():
        tid = spec["task_id"]
        if isinstance(data, list):                       # search: what the top-k cut returns
            seen = from_view(data[:K]); size = f"{len(data)} matches, {100 * (1 - K / len(data)):.0f}% withheld"
        else:                                            # document: complete lines in the first 4,000 characters
            seen = from_view(data); size = f"{len(data):,} chars, {100 * (1 - CAP / len(data)):.0f}% withheld"
        assert seen != truth, f"{tid}: the limit does not change the answer ({seen})"
        with open(os.path.join(HERE, "envs", f"{tid}.yaml"), "w") as fh:
            yaml.safe_dump(spec, fh, sort_keys=False, allow_unicode=True, width=120)
        reg.append(entry)
        print(f"{tid}  {size:28s}  truth {truth!s:34s} under the limit {seen}")
    json.dump(reg, open(os.path.join(HERE, "registry.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
