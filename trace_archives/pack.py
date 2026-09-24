#!/usr/bin/env python3
"""Pack each extracted trace directory into trace_archives/<arm>.tar.gz.

The archives are built to carry nothing but the traces: every entry is owned by
uid/gid 0 with no user or group name, every timestamp is fixed, entries are
sorted, and the gzip header records no filename or time. Packing the same
traces twice gives byte-identical archives. Run scrub_identifiers.py first.

Usage: python trace_archives/pack.py [arm ...]    # default: every traces*/ directory
"""
import os, sys, io, gzip, tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
EPOCH = 1756684800          # 2025-09-01 00:00 UTC, an arbitrary fixed time


def _clean(ti):
    ti.uid = ti.gid = 0
    ti.uname = ti.gname = ""
    ti.mtime = EPOCH
    ti.mode = 0o755 if ti.isdir() else 0o644
    return ti


def pack(arm):
    src = os.path.join(REPO, arm)
    paths = []
    for root, dirs, files in os.walk(src):
        dirs.sort()
        rel = os.path.relpath(root, REPO)
        if files or dirs:
            paths.append(rel)
        paths += [os.path.join(rel, f) for f in sorted(files) if f.endswith(".json")]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for rel in paths:
            full = os.path.join(REPO, rel)
            if os.path.isdir(full) and not any(q.startswith(rel + os.sep) and q.endswith(".json") for q in paths):
                continue                                   # no empty directories
            tar.add(full, arcname=rel, recursive=False, filter=_clean)
    out = os.path.join(HERE, f"{arm}.tar.gz")
    with open(out, "wb") as fh, gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0) as gz:
        gz.write(buf.getvalue())
    n = sum(1 for p in paths if p.endswith(".json"))
    print(f"  {arm}.tar.gz  {n} traces  {os.path.getsize(out)/1e6:.1f} MB")


def main(argv):
    arms = argv or sorted(d for d in os.listdir(REPO)
                          if d.startswith("traces") and os.path.isdir(os.path.join(REPO, d)))
    for a in arms:
        pack(a)


if __name__ == "__main__":
    main(sys.argv[1:])
