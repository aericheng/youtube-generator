"""Private hand-off repo for episode drafts written outside this PC (Claude Duet).

  python autopilot/handoff.py push          copy the reference files below into the hand-off clone, commit, push
  python autopilot/handoff.py take s4/ep04  pull the hand-off clone and copy that episode's three draft files
                                            into this repo (never overwrites an existing file)

The hand-off repo is private. Its name is not written in this (public) repo: the path of its local clone
is read from autopilot/handoff.local.json (git-ignored), e.g. {"clone": "C:/path/to/clone"}.
Drafts arrive there as pull requests the user merges. Nothing is merged by git into this repo: `take`
copies files, so the public repo's history never contains the hand-off repo's commits.
Exit codes for `take`: 0 = copied, 4 = no draft there (or it is incomplete), 5 = local files already exist,
1 = could not check (clone missing or dirty, pull failed, bad argument); nothing is copied in that case.
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCAL = Path(__file__).resolve().parent / "handoff.local.json"
try:
    CLONE = Path(json.loads(LOCAL.read_text(encoding="utf-8"))["clone"])
except (OSError, ValueError, KeyError):
    sys.exit(f"cannot read the clone path from {LOCAL.name} (see the docstring)")
README_AS = "PRODUCTION-README.md"   # the hand-off repo has its own README.md
FIXED = ["README.md", "series-plan.md", "autopilot/RUNBOOK.md"]
PER_EPISODE = ["facts.md", "outline.md", "exp/SPEC.md", "exp/README.md"]   # copied for every local episode that has them
DRAFT = ["facts.md", "outline.md", "exp/SPEC.md"]
EP_RE = re.compile(r"s\d+/ep\d+")


def reference():
    """Fixed files plus the document files of every episode folder that exists in this repo."""
    out = list(FIXED)
    for d in sorted(ROOT.glob("s*/ep*")):
        rel = d.relative_to(ROOT).as_posix()
        if d.is_dir() and EP_RE.fullmatch(rel) and (d / "facts.md").is_file():
            out += [f"{rel}/{f}" for f in PER_EPISODE if (d / f).is_file()]
    return out


def git(*args, check=True):
    r = subprocess.run(["git", "-C", str(CLONE), *args], capture_output=True, text=True, encoding="utf-8")
    if check and r.returncode != 0:
        sys.exit(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r


def require_clone():
    if not (CLONE / ".git").is_dir():
        sys.exit(f"hand-off clone not found: {CLONE}")
    if git("status", "--porcelain").stdout.strip():
        sys.exit("hand-off clone has uncommitted changes; look at it before continuing")
    git("pull", "--ff-only", "-q")


def push():
    require_clone()
    refs = reference()
    for rel in refs:
        src = ROOT / rel
        if not src.is_file():
            sys.exit(f"missing reference file: {rel}")
        dst = CLONE / (README_AS if rel == "README.md" else rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    git("add", "--", *[README_AS if r == "README.md" else r for r in refs])
    if not git("status", "--porcelain").stdout.strip():
        print("push: nothing changed")
        return
    git("commit", "-q", "-m", "Sync reference files from the production repo")
    git("push", "-q")
    print("push: synced", len(refs), "reference files")


def take(ep):
    if not EP_RE.fullmatch(ep):
        sys.exit(f"bad episode path: {ep} (expected like s4/ep04)")
    require_clone()
    src = [CLONE / ep / f for f in DRAFT]
    missing = [str(p.relative_to(CLONE)) for p in src if not p.is_file()]
    if missing:
        print("take: no complete draft in the hand-off repo; missing", ", ".join(missing))
        sys.exit(4)
    dst = [ROOT / ep / f for f in DRAFT]
    existing = [str(p.relative_to(ROOT)) for p in dst if p.exists()]
    if existing:
        print("take: local files already exist, nothing copied:", ", ".join(existing))
        sys.exit(5)
    for s, d in zip(src, dst):
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(s, d)
    head = git("log", "-1", "--format=%h %cs").stdout.strip()
    print(f"take: copied {len(DRAFT)} draft files for {ep} from hand-off commit {head}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["push"]:
        push()
    elif len(a) == 2 and a[0] == "take":
        take(a[1].replace("\\", "/").strip("/"))
    else:
        sys.exit(__doc__)
