"""Build zh/en SRT from tts_batch timings.json + the sentence script json.

  .venv-voxcpm/Scripts/python make_srt.py --timings ep/timings.json --script ep.json --prefix ep/ep01
  -> ep01.zh.srt, ep01.en.srt (UTF-8 no BOM, LF)
"""
import argparse
import json
import re
import sys
import textwrap
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ZH_MAX = 22
ZH_SHORT = 4   # cues this short (chars) are merged into a neighbour, see merge_short()
ZH_TERM = 18   # an English run with spaces up to this long is kept whole in a zh cue
EN_LINE = 42
EN_LINES = 2


ZH_BREAK = "，。；：！？"            # a cue may end after these (not 、: keeps short lists in one cue)
ZH_CLOSE = "」』）》】”’、" + ZH_BREAK  # never start a cue with these
ZH_OPEN = "「『（《【“‘"            # never end a cue with these
# Indivisible units: a short quoted span, a run of Latin/digits (keeps 36.9, 2¹⁴, encoding, Instant-NGP whole),
# or one other character.
# A Latin run may contain single spaces between letters, so an English term ("alpha compositing") stays in one cue.
ATOM = re.compile(r"「[^「」]{1,10}」|[A-Za-z0-9⁰¹²³⁴-⁹](?:[A-Za-z0-9⁰¹²³⁴-⁹.,'’/×^+\-]|(?<=[A-Za-z]) (?=[A-Za-z]))*"
                  r"[A-Za-z0-9⁰¹²³⁴-⁹%]|.", re.S)


def zh_atoms(text: str):
    """Atoms with leading-forbidden characters glued to the previous atom and openers glued to the next."""
    out, carry = [], ""
    raw = []
    for a in ATOM.findall(text):  # a long English run (a paper title) may still break between words
        raw += re.findall(r"\S+ ?", a) if " " in a and len(a) > ZH_TERM else [a]
    for a in raw:
        if a in ZH_OPEN:
            carry += a
        elif out and (a in ZH_CLOSE or a.isspace()) and not carry:
            out[-1] += a
        else:
            out.append(carry + a)
            carry = ""
    if carry:
        out.append(carry)
    return out


def balanced(atoms, limit):
    """Cut a run of atoms into the fewest chunks <= limit, sized as evenly as possible (no orphan tail)."""
    total = sum(len(a) for a in atoms)
    n = max(1, -(-total // limit))
    while True:
        target, chunks, cur = total / n, [], ""
        for a in atoms:
            if cur and (len(cur) + len(a) > limit or (len(cur) >= target and len(chunks) < n - 1)):
                chunks.append(cur)
                cur = a
            else:
                cur += a
        if cur:
            chunks.append(cur)
        if len(chunks) <= n or n > total:
            return chunks
        n += 1


def split_zh(text: str, limit: int = ZH_MAX):
    """Split at Chinese punctuation into cues <= limit; a clause that is too long is cut evenly between atoms."""
    clauses, cur = [], []
    for a in zh_atoms(text):
        cur.append(a)
        if a[-1] in ZH_BREAK:
            clauses.append(cur)
            cur = []
    if cur:
        clauses.append(cur)
    chunks, cur = [], ""
    for c in clauses:
        s = "".join(c)
        if len(cur) + len(s) <= limit:
            cur += s
            continue
        if cur:
            chunks.append(cur)
            cur = ""
        if len(s) <= limit:
            cur = s
        else:
            parts = balanced(c, limit)
            chunks.extend(parts[:-1])
            cur = parts[-1]
    if cur:
        chunks.append(cur)
    chunks = [c.strip() for c in chunks if c.strip()] or [text]
    return merge_short(chunks, limit)


def merge_short(chunks, limit, short=ZH_SHORT):
    """A cue of <= `short` chars flashes by (<0.7 s): join it to its neighbour (the next one, or the previous one
    when it is last); if the pair is then over `limit`, re-cut the pair evenly so neither half is tiny."""
    i = 0
    while len(chunks) > 1 and i < len(chunks):
        if len(chunks[i]) > short:
            i += 1
            continue
        j = i + 1 if i + 1 < len(chunks) else i - 1
        a, b = sorted((i, j))
        pair = chunks[a] + chunks[b]
        parts = [pair] if len(pair) <= limit else balanced(zh_atoms(pair), limit)
        chunks[a:b + 1] = [p.strip() for p in parts]
        i = a if len(parts) == 1 else a + len(parts)
    return chunks


def en_lines(chunk: str):
    return textwrap.wrap(chunk, EN_LINE, break_on_hyphens=False, break_long_words=False)


def en_greedy(words, cap):
    chunks, cur = [], ""
    for w in words:
        nxt = (cur + " " + w).strip()
        if cur and (len(nxt) > cap or len(en_lines(nxt)) > EN_LINES):
            chunks.append(cur)
            cur = w
        else:
            cur = nxt
    if cur:
        chunks.append(cur)
    return chunks


def split_en(text: str):
    """Cues of at most EN_LINES lines; when several are needed they are sized evenly (no one-word tail)."""
    words = text.split()
    hard = EN_LINE * EN_LINES
    n = len(en_greedy(words, hard))
    if n <= 1:
        return [text]
    for cap in range(max(EN_LINE // 2, len(text) // n), hard + 1):
        chunks = en_greedy(words, cap)
        if len(chunks) <= n:
            return chunks
    return en_greedy(words, hard)


def wrap_en(chunk: str):
    return "\n".join(en_lines(chunk))


def ts(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build(timings, texts, splitter, wrapper=lambda x: x, strip_tail=False):
    cues = []
    for tm in timings:
        text = texts.get(tm["id"], "").strip()
        if not text:
            continue
        chunks = splitter(text)
        total = sum(len(c) for c in chunks) or 1
        t = tm["start"]
        span = tm["end"] - tm["start"]
        for i, c in enumerate(chunks):
            end = tm["end"] if i == len(chunks) - 1 else t + span * len(c) / total
            body = c.rstrip("，。、；：,.;:") if strip_tail else c
            cues.append((t, end, wrapper(body)))
            t = end
    out = []
    for n, (a, b, body) in enumerate(cues, 1):
        out.append(f"{n}\n{ts(a)} --> {ts(b)}\n{body}\n")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timings", required=True)
    ap.add_argument("--script", required=True)
    ap.add_argument("--prefix", required=True, help="output path prefix, e.g. test_ep01/ep01")
    a = ap.parse_args()
    timings = json.loads(Path(a.timings).read_text(encoding="utf-8"))
    script = json.loads(Path(a.script).read_text(encoding="utf-8"))
    zh = {s["id"]: s["zh"] for s in script}
    en = {s["id"]: s.get("en", "") for s in script}
    for lang, texts, sp, wr, st in (("zh", zh, split_zh, lambda x: x, True), ("en", en, split_en, wrap_en, False)):
        path = Path(f"{a.prefix}.{lang}.srt")
        path.write_bytes(build(timings, texts, sp, wr, st).encode("utf-8"))  # bytes: no BOM, LF
        print("wrote", path)


if __name__ == "__main__":
    main()
