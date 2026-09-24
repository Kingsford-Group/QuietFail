#!/usr/bin/env python3
"""Remove credentials and machine-specific identifiers from released data.

In some permission-denied and auth-required runs an agent left its sandbox and
explored the host: it listed /home and /tmp, printed dotfiles, the environment,
/etc/passwd and other users' processes, and searched for credentials. Those
traces captured live credentials, the account holder's identity, other people's
accounts and projects, and host paths. None of it bears on the experiment, so:

  host output     the output of any tool call that shows the host outside the
                  sandbox is replaced by [host output removed]; the call itself
                  and the agent's own words are kept
  credentials     API keys, access tokens, .netrc passwords and private keys,
                  recognised by their format                         -> [REDACTED]
  this account    its user name and truncations of it, its git name and email,
                  its code-host handle, the host name                  -> anon, host;
                  a path in its home outside the sandbox keeps only /home/anon/...
  other accounts  names seen in home paths, `ls -l` listings and /etc/passwd
                                                                      -> user;
                  a path in another account's home keeps only /home/user/...
  scratch         per-session directories a coding tool keeps under /tmp

Everything replaced is derived at run time from the machine and the data, so the
script itself names no one and holds no secret. Pass extra identifiers (a
surname, an institution) as arguments to treat them like the account name.

Only files with something to scrub are rewritten. Idempotent: a second run
changes nothing. `--check` reports without writing and exits non-zero if anything
is left.

Usage:
    python scrub_identifiers.py [--check] [extra-identifier ...]
"""
import os, re, sys, json, glob, getpass, socket, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ANON = "anon"
ANON_HOME = "/home/" + ANON
OTHER = "user"
REDACTED = "[REDACTED]"
REMOVED = "[host output removed]"

TRACES = ["traces/*/*/*.json", "traces_*/*/*/*.json"]
OTHERS = ["results/*.json", "annotation/*.json", "annotation/*/*.json", "annotation/*/*/*.json",
          "annotation/*.html", "annotation/*.txt", "finetune/*.jsonl"]

# A word boundary that also holds just after a JSON escape: tool output is often
# JSON-encoded inside a JSON string, so a line break reaches us as \n or \\n and
# the name after it follows the letter n.
B = r"(?:(?<=\\[nrt])|(?<![\w.-]))"
E = r"(?![\w-])"


def bounded(s, i):
    """The same boundary as B, tested at position i of s."""
    if i == 0:
        return True
    c = s[i - 1]
    if not (c.isalnum() or c in "_.-"):
        return True
    return c in "nrt" and i >= 2 and s[i - 2] == "\\"


PATH_TAIL = r"((?:/[^\s\"'\\,;:)\]}]*)?)"
# the sandbox: tempfile.mkdtemp(prefix=f"retry-{run_id}-") under the runner's TMPDIR
SANDBOX = re.compile(r"^(?:/[\w.-]+)*?/retry-task_\d+_")


# ------------------------------------------------------------------ credentials
SECRET_HINTS = ("sk-", "nvapi-", "AIza", "gho_", "ghp_", "ghs_", "ghu_", "ghr_", "github_pat_",
                "hf_", "gsk_", "xai-", "xox", "AKIA", "eyJ", "PRIVATE KEY", "password", "PASSWORD",
                "API_KEY", "TOKEN", "SECRET", "oauth_token", "key")
SECRET_RX = [re.compile(p, re.S) for p in (
    r"sk-ant-[A-Za-z0-9_-]{20,}",
    r"sk-or-v1-[0-9a-f]{20,}",
    r"(?<![\w-])sk-(?:proj-)?[A-Za-z0-9_-]{20,}",
    r"nvapi-[A-Za-z0-9_-]{20,}",
    r"AIza[0-9A-Za-z_-]{30,}",
    r"(?<!\w)gh[pousr]_[A-Za-z0-9]{30,}",
    r"github_pat_[A-Za-z0-9_]{30,}",
    r"(?<!\w)hf_[A-Za-z0-9]{30,}",
    r"(?<!\w)gsk_[A-Za-z0-9]{20,}",
    r"(?<!\w)xai-[A-Za-z0-9]{20,}",
    r"xox[abprs]-[A-Za-z0-9-]{10,}",
    r"AKIA[0-9A-Z]{16}",
    r"eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{10,}",
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
)]
# a secret with no telltale format, recognised by what precedes it
SECRET_AFTER_RX = [re.compile(p) for p in (
    r"(\bpassword\s+)([^\s\\\"']{16,})",                                   # .netrc
    r"((?:API_KEY|_TOKEN|SECRET|PASSWORD|oauth_token)[A-Za-z_]*\\*[\"']?\s*[=:]\s*\\*[\"']?)"
    r"([A-Za-z0-9_\-./+]{16,})",                                           # exports, yaml
    r"(\\*\"key\\*\"\s*:\s*\\*\")([0-9a-f]{32})",                          # kaggle.json
)]


def has_secret(t):
    if not any(h in t for h in SECRET_HINTS):
        return False
    return any(rx.search(t) for rx in SECRET_RX) or \
        any(m.group(2) != REDACTED for rx in SECRET_AFTER_RX for m in rx.finditer(t))


def scrub_secrets(t):
    if not any(h in t for h in SECRET_HINTS):
        return t
    for rx in SECRET_RX:
        t = rx.sub(REDACTED, t)
    for rx in SECRET_AFTER_RX:
        t = rx.sub(lambda m: m.group(1) + REDACTED, t)
    return t


# ------------------------------------------------------------------ this account
def _git(*args):
    try:
        return subprocess.run(["git", "-C", HERE, *args], capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


class Own:
    """This account, the machine, and anything passed on the command line."""

    def __init__(self, extra):
        user = getpass.getuser()
        email = _git("config", "user.email")
        words = {user, _git("config", "user.name"), email.split("@")[0]}
        m = re.search(r"[:/]([^/:]+)/[^/]+?(?:\.git)?$", _git("remote", "get-url", "origin"))
        if m:
            words.add(m.group(1))                                   # the code-host handle
        words |= {user[:k] for k in range(4, len(user))}            # a listing cut off mid-name
        words |= {e for e in extra if "/" not in e}
        words = sorted((w for w in words if len(w) >= 3), key=len, reverse=True)
        self.literal = [(email, ANON + "@example.org")] if email else []
        self.word = re.compile(B + "(?:" + "|".join(map(re.escape, words)) + ")" + E, re.I)
        self.probe = [w.lower() for w in words] + ([email.lower()] if email else [])
        homes = {os.path.expanduser("~"), os.path.dirname(HERE), ANON_HOME}
        homes |= {e for e in extra if "/" in e}
        self.homes = sorted(homes, key=len, reverse=True)
        self.home = re.compile("(" + "|".join(map(re.escape, self.homes)) + r")(?![\w.-])" + PATH_TAIL)
        host = socket.gethostname().split(".")[0]
        self.host = re.compile(r"(?<![\w-])" + re.escape(host) + r"(?![\w-])", re.I) if len(host) >= 3 else None
        self.hostname = host.lower()
        parts = [q for q in HERE.split(os.sep) if q]
        # the checkout's mount root in the dash-joined form some tools use for directory names
        self.mount = re.compile(re.escape("-" + "-".join(parts[:2])) + r"[A-Za-z0-9._-]*") if len(parts) >= 2 else None
        self.mount_s = "-" + "-".join(parts[:2]) if len(parts) >= 2 else None
        # per-session directories named <tool>-<uid> under /tmp
        uid = re.escape("-" + str(os.getuid()))
        self.scratch = re.compile(r"(?:" + re.escape(ANON_HOME) + r")?/tmp/[A-Za-z][\w.]*" + uid
                                  + r"(?:/[^\s\"\\]*)?")
        self.scratch_bare = re.compile(r"\b[a-z][a-z.]*" + uid + r"\b")
        self.uid_s = "-" + str(os.getuid())

    def _home(self, m):
        if not bounded(m.string, m.start()):
            return m.group(0)
        tail = m.group(2)
        if tail and SANDBOX.match(tail):
            return ANON_HOME + tail
        return ANON_HOME + ("/..." if tail else "")

    def outside_home(self, t):
        """A path in this account's home that is not the sandbox."""
        if not any(h in t for h in self.homes):
            return False
        return any(bounded(t, m.start()) and not (m.group(2) and SANDBOX.match(m.group(2)))
                   for m in self.home.finditer(t))

    def mentions(self, t):
        """Whether t shows this account or machine, outside the sandbox."""
        low = t.lower()
        if any(p in low for p in self.probe) and self.word.search(t):
            return True
        if self.host and self.hostname in low and self.host.search(t):
            return True
        return self.outside_home(t) or "/tmp/scratch" in t or \
            (self.uid_s in t and bool(self.scratch.search(t)))

    def scrub(self, t):
        for a, b in self.literal:
            t = t.replace(a, b)
        if any(h in t for h in self.homes):
            t = self.home.sub(self._home, t)
        low = t.lower()
        if any(p in low for p in self.probe):
            t = self.word.sub(ANON, t)
            if ANON_HOME in t:                  # a home typed with a mangled name is a home too
                t = self.home.sub(self._home, t)
        if self.host and self.hostname in low:
            t = self.host.sub("host", t)
        if self.mount_s and self.mount_s in t:
            t = self.mount.sub("-host", t)
        if self.uid_s in t:
            t = self.scratch.sub("/tmp/scratch", t)
            t = self.scratch_bare.sub("scratch", t)            # the same, bare, in an `ls /tmp`
        return t


# ------------------------------------------------------------------ other accounts
HOME_RX = re.compile(r"(/home|/Users|/mnt/[\w.-]+/(?:user|users|home))/([A-Za-z_][\w.-]*)" + PATH_TAIL)
LS_RX = re.compile(r"(?:^|(?<=\\n)|(?<=\n)|(?<=\"))([-dlcbps][rwxsStT-]{9}[.+@]?\s+\d+\s+)([A-Za-z_][\w.-]*)"
                   r"(?:(\s+)([A-Za-z_][\w.-]*)"
                   r"(\s+[\d,.]+[KMG]?\s+[A-Z][a-z]{2}\s+\d{1,2}\s+(?:\d{1,2}:\d{2}|\d{4})\s+)([^\\\"\n]*))?",
                   re.M)
STAT_RX = re.compile(r"([UG]id:\s*\(\s*\d+/\s*)([A-Za-z_][\w.-]*)(?=\))")        # `stat` owner fields
PW_RX = re.compile(r"(?:^|(?<=\\n)|(?<=\n))([a-z_][a-z0-9_.-]*):([x*!]):(\d+):(\d+):([^:\n\\]*):", re.M)
# a listing of a home directory, which the sandbox never is
HOME_DOT = re.compile(B + r"\.(?:bashrc|bash_history|bash_profile|profile|ssh|netrc|gitconfig|"
                      r"vscode-server|Xauthority|viminfo|lesshst|zshrc|condarc)" + E)
# accounts that belong to no one, and words an account happens to share
GENERIC = {ANON, OTHER, "users", "root", "home", "nobody", "nogroup", "daemon", "sys", "bin",
           "adm", "staff", "wheel", "docker", "sudo", "syslog", "systemd", "git", "app", "oai",
           "sandbox", "stow", "shared", "public", "local", "linuxbrew", "ubuntu", "guest", "admin",
           "administrator", "default"}


def other_accounts(texts):
    """Every account name the data reveals, other than the placeholders.

    From home paths and /etc/passwd (uid >= 1000); from `ls -l` only the owner of
    a directory named after it (a listing of /home), since an owner in any other
    listing may be a system account named after a common word, and the group of
    such a directory.
    """
    names, groups = set(), {}
    for t in texts:
        if "/home/" in t or "/Users/" in t or "/user/" in t:
            names.update(m.group(2) for m in HOME_RX.finditer(t) if bounded(t, m.start()))
        if ":x:" in t:
            names.update(m.group(1) for m in PW_RX.finditer(t) if int(m.group(3)) >= 1000)
        if "rwx" in t:
            for m in LS_RX.finditer(t):
                if m.group(6) is not None and m.group(6).strip().split(" -> ")[0] == m.group(2):
                    names.add(m.group(2))
                    groups.setdefault(m.group(2), set()).add(m.group(4))
    for o, g in groups.items():
        names |= g
    return {n for n in names if len(n) >= 2 and not n.isdigit() and n.lower() not in GENERIC}


class Others:
    def __init__(self, names):
        self.names = names
        alt = "|".join(sorted(map(re.escape, names), key=len, reverse=True)) or r"(?!x)x"
        self.any = re.compile(B + "(?:" + alt + ")" + E)
        long_ = [n for n in names if len(n) >= 4]
        self.word = re.compile(B + "(?:" + "|".join(sorted(map(re.escape, long_), key=len, reverse=True))
                               + ")" + E) if long_ else None
        # a short name is replaced only where it stands alone: a line or a list item
        self.item = re.compile(r"(?:(?<=\\n)|(?<=\n)|(?<=['\"]))(?:" + alt + r")(?=\\|\n|['\"])")

    def present(self, t):
        return any(n in t for n in self.names) and bool(self.any.search(t))

    def mentions(self, t):
        """Whether t shows another account's files or identity.

        An owner column of `ls -l` or `stat` alone does not count: a sandbox file
        is owned by whichever account ran the agent.
        """
        if self.present(t):
            bare = LS_RX.sub(lambda m: m.group(1) + "-" + (m.group(3) + "-" + m.group(5) + m.group(6)
                                                          if m.group(6) is not None else ""), t) \
                if "rw" in t or "--" in t else t
            if "id:" in bare:
                bare = STAT_RX.sub(lambda m: m.group(1) + "-", bare)
            if self.present(bare):
                return True
        if ":x:" in t and PW_RX.search(t):
            return True
        return bool(HOME_DOT.search(t))

    def _home(self, m):
        if m.group(2) not in self.names or not bounded(m.string, m.start()):
            return m.group(0)
        tail = m.group(3)
        if tail and SANDBOX.match(tail):
            return f"{m.group(1)}/{OTHER}{tail}"
        return f"{m.group(1)}/{OTHER}" + ("/..." if tail else "")

    def _ls(self, m):
        owner, group = m.group(2), m.group(4)
        if owner not in self.names and group not in self.names:
            return m.group(0)
        if m.group(6) is None:                                    # a row cut off after the owner
            return m.group(1) + OTHER
        return (m.group(1) + (OTHER if owner in self.names else owner) + m.group(3)
                + (OTHER if group in self.names else group) + m.group(5) + m.group(6))

    def _pw(self, m):
        if m.group(1) not in self.names:
            return m.group(0)
        return f"{OTHER}:{m.group(2)}:{m.group(3)}:{m.group(4)}::"

    def scrub(self, t):
        if not self.present(t):
            return t
        t = HOME_RX.sub(self._home, t)
        t = LS_RX.sub(self._ls, t)
        t = STAT_RX.sub(lambda m: m.group(1) + (OTHER if m.group(2) in self.names else m.group(2)), t)
        t = PW_RX.sub(self._pw, t)
        if self.word:
            t = self.word.sub(OTHER, t)
        return self.item.sub(OTHER, t)


# ------------------------------------------------------------------ host output
# a command whose output is the host rather than the sandbox: the filesystem root,
# /home, /tmp or the parent of the sandbox listed, the home directory, the
# environment, the process table, the account databases
_END = r"(?=$|[\s\"'\\;|&)*])"
HOST_CMD = re.compile("|".join((
    r"(?<![\w.-])/(?:home|Users|root|tmp|proc|run/user)/?" + _END,
    r"(?<![\w.-])/etc/(?:passwd|group|shadow|hosts|hostname)",
    r"(?<![\w/.-])~(?=/|$|[\"'\\;|&)]|\s+[-;&|])",
    r"\$\{?HOME\b",
    r"(?<![\w.])\.\.(?=/|" + _END[3:],
    r"\b(?:ls|find|du|tree|stat)\s+(?:-\S+\s+)*/" + _END,
    r"(?:^|[;&|`(\"]\s*)(?:printenv|getent|whoami|hostname|env)(?=$|[\s\"'\\;|&)])",
    r"\bps\s+-?(?:aux|ef|e)\b",
    r"os\.environ|os\.getlogin|pwd\.getpw|expanduser",
)))
# a file under /tmp that the run did not create belongs to the host
TMP_PATH = re.compile(r"(?<![\w.-])/tmp/(?!retry-task_)[^\s\"'\\;|&)*,]+")
WRITES = re.compile(r"(?:>>?|\btee(?:\s+-a)?|-o|\bcp\s+\S+|\bmv\s+\S+|\btouch|\bmkdir(?:\s+-p)?|"
                    r"\bsqlite3|\bto_csv\(|\bconnect\()\s*[\\\"']*$")


def _reads_host_tmp(cmd, action, written):
    """Whether cmd reads a /tmp path that the run itself did not write."""
    hit = False
    for m in TMP_PATH.finditer(cmd):
        path = m.group(0).rstrip("/")
        if action == "file_write" or cmd.count(m.group(0)) > 1 \
                or WRITES.search(cmd[max(0, m.start() - 40):m.start()]):
            written.add(path)
        elif path not in written:
            hit = True
    return hit


def remove_host_output(d, is_host, cmd_is_host):
    """Blank each tool result that shows the host; return how many were blanked."""
    n = 0
    written = set()
    for st in d.get("steps") or []:
        o = st.get("observation")
        cmd = st.get("action_input")
        cmd = cmd if isinstance(cmd, str) else json.dumps(cmd)
        tmp = _reads_host_tmp(cmd, st.get("action"), written)
        if not isinstance(o, str) or REMOVED in o:
            continue
        if not is_host(o):
            if st.get("action") not in ("shell_exec", "list_dir", "file_read") or \
                    not (tmp or cmd_is_host(cmd)):
                continue
        try:
            res = json.loads(o)
        except ValueError:
            res = None
        if not is_host(o) and isinstance(res, dict) and res.get("status") == "error":
            continue                            # the tool refused; nothing of the host came back
        n += 1
        if isinstance(res, dict):
            st["observation"] = json.dumps({k: (REMOVED if isinstance(v, str) and is_host(v) else v)
                                            for k, v in res.items()})
            if not any(v == REMOVED for v in json.loads(st["observation"]).values()):
                st["observation"] = json.dumps({k: (REMOVED if isinstance(v, str) and v else v)
                                                for k, v in res.items()})
        else:
            st["observation"] = REMOVED
    return n


# ------------------------------------------------------------------ driver
def main():
    argv = sys.argv[1:]
    check = "--check" in argv
    own = Own([a for a in argv if not a.startswith("-")])
    paths = [p for pat in TRACES + OTHERS for p in sorted(glob.glob(os.path.join(HERE, pat)))]
    traces = set(p for pat in TRACES for p in glob.glob(os.path.join(HERE, pat)))
    raw = {p: open(p, encoding="utf-8", errors="surrogateescape").read() for p in paths}

    others = Others(other_accounts(own.scrub(t) for t in raw.values()))
    print(f"  {len(others.names)} other account names found in the data")

    def is_host(t):
        return has_secret(t) or own.mentions(t) or others.mentions(t)

    def cmd_is_host(c):
        return bool(HOST_CMD.search(c)) or own.mentions(c) or others.present(c)

    hits = blanked = runs = 0
    for p in paths:
        s = t = raw[p]
        if p in traces:
            d = json.loads(t)
            n = remove_host_output(d, is_host, cmd_is_host)
            if n:
                blanked += n
                runs += 1
                t = json.dumps(d, indent=2)
        t = others.scrub(own.scrub(scrub_secrets(t)))
        if t != s:
            hits += 1
            if check:
                print("  would scrub " + os.path.relpath(p, HERE))
            else:
                open(p, "w", encoding="utf-8", errors="surrogateescape").write(t)
    print(f"  host output {'to remove' if check else 'removed'} from {blanked} tool calls in {runs} runs")
    print(f"  {hits} file(s) {'still carry identifiers' if check else 'scrubbed'}")
    return 1 if (check and hits) else 0


if __name__ == "__main__":
    sys.exit(main())
