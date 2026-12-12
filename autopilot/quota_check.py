"""Quota gate for the explainer autopilot: may this run keep working?

  python autopilot/quota_check.py            -> prints one line, exit 0 = go, 3 = stop (over a limit)

Reads C:/Users/user/.claude/sl-usage-cache.json (refreshed about every 5 min by the statusline and the
claude status watcher; same source as ops-audit/scripts/quota-gate.mjs).
Limits: stop at 7-day usage >= 50 % (lowered from 70 % on 2026-12-12 so the rest of the week stays free for
the user's other work), or 5-hour usage >= 80 %. The two numbers live only in WEEK_LIMIT / FIVE_LIMIT below.
A window whose resets_at has passed counts as 0 %. Fail-open like quota-gate.mjs: a missing, broken or
stale (> 20 min) cache prints a warning and exits 0, because the run re-checks between stages.
Also writes autopilot/heartbeat.txt (time + decision), which ops-audit health-check watches.
"""
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

CACHE = Path("C:/Users/user/.claude/sl-usage-cache.json")
HERE = Path(__file__).resolve().parent
WEEK_LIMIT, FIVE_LIMIT = 50.0, 80.0


def pct(win):
    if not isinstance(win, dict) or win.get("utilization") is None:
        return None, None
    reset = win.get("resets_at")
    try:
        r = datetime.fromisoformat(reset) if reset else None
    except ValueError:
        r = None
    if r and r <= datetime.now(timezone.utc):
        return 0.0, r
    return float(win["utilization"]), r


def main():
    decision, code = "", 0
    try:
        age_min = (time.time() - os.path.getmtime(CACHE)) / 60
        d = json.loads(CACHE.read_text(encoding="utf-8"))
        five, r5 = pct(d.get("five_hour"))
        week, r7 = pct(d.get("seven_day"))
        if five is None and "five_hour" in d and d["five_hour"] is None:
            five, r5 = 0.0, None   # the cache reports no active 5-hour window (seen from 2026-12-10); gate on the week
        if age_min > 20 or five is None or week is None:
            decision = f"warn cache stale or incomplete (age {age_min:.0f} min) -> go"
        elif week >= WEEK_LIMIT:
            decision, code = f"stop week {week:.0f}% >= {WEEK_LIMIT:.0f}% (resets {r7:%Y-%m-%d %H:%M} UTC)", 3
        elif five >= FIVE_LIMIT:
            decision, code = f"stop 5h {five:.0f}% >= {FIVE_LIMIT:.0f}% (resets {r5:%H:%M} UTC)", 3
        else:
            decision = f"go week {week:.0f}% 5h {five:.0f}%"
    except (OSError, ValueError) as e:
        decision = f"warn cache unreadable ({type(e).__name__}) -> go"
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} quota {decision}"
    (HERE / "heartbeat.txt").write_text(line + "\n", encoding="utf-8")
    print(line)
    sys.exit(code)


if __name__ == "__main__":
    main()
