import json, re, sys
sys.stdout.reconfigure(encoding="utf-8", newline="\n")
P = "C:/Users/user/Desktop/dev/youtube generator/s4/ep02/script.draft.json"
items = json.load(open(P, encoding="utf-8"))
CAP = {1: 50, 2: 55, 3: 65, 4: 90, 5: 85, 6: 70, 7: 65, 8: 75, 9: 60, 10: 25}
REPLACE = [(r"\bmultiresolution\b", "multi-resolution"), (r"\bNeRF\b", "nerf"), (r"\b3D\b", "three D"),
           (r"\b2D\b", "two D"), (r"(\d)\s*×", r"\1 times")]

def words(t):
    n = 0
    for tok in t.split():
        n += 3 if "{{" in tok else 1
    return n

def rwords(t):  # tts-style regex count after REPLACE, placeholder = 3
    for a, b in REPLACE:
        t = re.sub(a, b, t)
    ph = len(re.findall(r"\{\{[^}]+\}\}", t))
    t = re.sub(r"\{\{[^}]+\}\}", " ", t)
    return len(re.findall(r"[A-Za-z0-9']+", t)) + 3 * ph

def spoken(d, main=None):
    return d.get("say_en") or d["en"]

def opts(it):
    out = [("main", words(spoken(it)), rwords(spoken(it)))]
    for i, v in enumerate(it.get("variants", [])):
        if v.get("omit"):
            out.append((f"v{i}", 0, 0)); continue
        w = v.get("words_est") or words(spoken(v))
        out.append((f"v{i}", w, v.get("words_est") or rwords(spoken(v))))
    return out

# sanity: ids, fields
ok = True
prev = {}
for it in items:
    for k in ("id", "seg", "en", "zh", "src", "visual"):
        if k not in it:
            print("MISSING", it.get("id"), k); ok = False
    s, n = it["id"][1:].split("_")
    assert int(s) == it["seg"], it["id"]
    exp = prev.get(it["seg"], 0) + 1
    if int(n) != exp:
        print("ID GAP", it["id"]); ok = False
    prev[it["seg"]] = int(n)
    # placeholders defined?
    txts = [it["en"], it["zh"], it.get("say_en", "")] + [v.get(k, "") for v in it.get("variants", []) for k in ("en", "zh", "say_en")]
    used = set(re.findall(r"\{\{([^}]+)\}\}", " ".join(txts)))
    if used and not it.get("pending"):
        print("PLACEHOLDER IN NON-PENDING", it["id"]); ok = False
    miss = used - set(it.get("placeholders", {}))
    if miss:
        print("UNDEFINED PH", it["id"], miss); ok = False
    # main = longest?
    o = opts(it)
    if len(o) > 1:
        mx = max(x[1] for x in o[1:] if not it["variants"][int(x[0][1:])].get("words_est"))
        if o[0][1] < mx:
            print("MAIN NOT LONGEST", it["id"], o[0][1], mx)
    # sentence length
    for v in [it] + it.get("variants", []):
        if v.get("omit"): continue
        t = spoken(v)
        for sent in re.split(r"(?<=[.?!;])\s+", t):
            w = words(sent)
            if w > 35:
                print("LONG SENT", it["id"], w, sent[:60])
print("structure ok" if ok else "structure problems")

def best(it):
    return max(x[1] for x in opts(it))
def rbest(it):
    return max(x[2] for x in opts(it))

byid = {it["id"]: it for it in items}
rows = []
tot_w = tot_n = tot_r = 0
for s in range(1, 11):
    its = [it for it in items if it["seg"] == s]
    if s == 7:
        v = lambda i, k: (words(spoken(byid[i]["variants"][k])) if not byid[i]["variants"][k].get("words_est") else byid[i]["variants"][k]["words_est"])
        base = sum(best(byid[i]) for i in ("s7_01", "s7_02", "s7_03"))
        p1 = base + best(byid["s7_04"]) + v("s7_05", 0) + max(v("s7_06", k) for k in range(9))
        p2 = base + best(byid["s7_04"]) + v("s7_05", 0) + v("s7_06", 9)
        p3 = base + v("s7_05", 1) + v("s7_06", 9)
        print(f"seg7 paths: P1 non-upgraded+same-class {p1}/6 items; P2 non-upgraded+split {p2}/6; P3 upgraded {p3}/5")
        w = max(p1, p2, p3); n = 6
        rb = 0
    else:
        w = sum(best(it) for it in its); n = len(its); rb = sum(rbest(it) for it in its)
    cap = CAP[s] * 2.5
    rows.append((s, n, w, rb, cap, "OK" if w <= cap else "OVER"))
    tot_w += w; tot_n += n; tot_r += rb
for r in rows:
    print("seg %2d items %2d words %4d (regex %4d) cap %6.1f %s" % r)
dur = tot_w / 2.5 + tot_n * 0.35
print(f"TOTAL words {tot_w} (regex {tot_r}) items {tot_n} est {dur:.1f}s ({tot_w/2.5:.1f} + {tot_n*0.35:.2f})")
print("pending", sum(1 for it in items if it.get("pending")), "placeholders", len({k for it in items for k in it.get("placeholders", {})}))
for it in items:
    o = opts(it)
    print(it["id"], [x[1] for x in o])
