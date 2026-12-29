"""Tables of the report that go beyond accuracy; reads results/, data/ and logs/, no LLM.   python -m bkg.analyse

1. test accuracy by word type  2. paired bootstrap over sentences  3. what the agent's links fix and break
4. intrinsic precision of the agent's links, on the forms that also occur in UD
"""
import collections, json, os, random
from .corpus import SPLITS, norm, split
from .kg import DEFAULT, KG
from .llm import LOG

CONV = {"an", "un", "ne", "da", "prpers", "indirect", "direct"}     # gold lemmas that are treebank conventions
SYSTEMS = {"copy": None, "Llama zero-shot": "baseline@llama-3.1-8b-instruct", "Llama 1 sent./request": "baseline@llama-3.1-8b-instruct-bs1",
           "Llama + conventions": "baseline-conv@llama-3.1-8b-instruct-bs1", "seed graph": "rules-seed",
           "tools without LLM": f"tools-{DEFAULT}", "v1": "v1@llama-3.1-8b-instruct", "agent graph": f"rules-{DEFAULT}", "v4": f"v4-{DEFAULT}@llama-3.1-8b-instruct",
           "GPT-5": "baseline@gpt-5", "GPT-5 + conventions": "baseline-conv@gpt-5"}


def load(name):
    path = f"results/test_{name}.json"
    return [r["pred"] for r in json.load(open(path, encoding="utf-8"))] if os.path.exists(path) else None


gold = split("test")
preds = {k: ([[f for f, _ in s] for s in gold] if v is None else load(v)) for k, v in SYSTEMS.items()}
ok = {k: [[norm(p) == norm(g) for p, (_, g) in zip(ps, s)] for ps, s in zip(P, gold)] for k, P in preds.items() if P}
TYPES = {"all": lambda f, g: True, "conventions": lambda f, g: g in CONV, "other words": lambda f, g: g not in CONV,
         "form != lemma": lambda f, g: f != g, "form = lemma": lambda f, g: f == g}

print("1. Test accuracy by word type")
masks = {t: [[c(norm(f), norm(g)) for f, g in s] for s in gold] for t, c in TYPES.items()}
size = {t: sum(map(sum, m)) for t, m in masks.items()}
print(f"{'':24}" + "".join(f"{t + ' (' + str(size[t]) + ')':>22}" for t in TYPES))
for k, O in ok.items():
    print(f"{k:24}" + "".join(f"{sum(o and x for a, b in zip(O, m) for o, x in zip(a, b)) / size[t]:>22.1%}" for t, m in masks.items()))

print("\n2. Differences in points, 95% interval (paired bootstrap over sentences)")
random.seed(0)
for a, b in [("seed graph", "copy"), ("agent graph", "seed graph"), ("v4", "agent graph"), ("GPT-5", "agent graph"),
             ("GPT-5 + conventions", "agent graph"), ("Llama zero-shot", "copy"), ("Llama 1 sent./request", "copy"),
             ("tools without LLM", "seed graph"), ("agent graph", "tools without LLM")]:
    if a in ok and b in ok:
        d = [(sum(x) - sum(y), len(x)) for x, y in zip(ok[a], ok[b])]
        pts = lambda s: 100 * sum(x for x, _ in s) / sum(n for _, n in s)
        boot = sorted(pts(random.choices(d, k=len(d))) for _ in range(5000))
        print(f"   {a} - {b}: {pts(d):+.1f} [{boot[125]:+.1f}, {boot[4875]:+.1f}]")

print("\n3. Agent links on test")
cells = [(norm(f), norm(g), p, x, y) for s, P, X, Y in zip(gold, preds["agent graph"], ok["seed graph"], ok["agent graph"])
         for (f, g), p, x, y in zip(s, P, X, Y)]
broken = collections.Counter(f"{f} -> {p} ({g})" for f, g, p, x, y in cells if x and not y)
print(f"   fixed: {sum(y and not x for *_, x, y in cells)}, broken: {sum(broken.values())}, e.g. {[b for b, _ in broken.most_common(8)]}")

print("\n4. Precision of accepted agent links whose form occurs in UD (lemma = one of its gold lemmas)")
ud = collections.defaultdict(set)
for sp in SPLITS:
    for s in split(sp):
        for f, g in s:
            ud[norm(f)].add(norm(g))
count = collections.defaultdict(lambda: [0, 0, 0])
for tag in (DEFAULT.replace("v3.3", "v3.2"), DEFAULT):
    for d in map(json.loads, filter(str.strip, open(f"{LOG}/agent_log_{tag}.jsonl", encoding="utf-8"))):
        if d["accepted"]:
            c = count[d["pass"]]
            c[0] += 1
            c[1] += d["form"] in ud
            c[2] += d["form"] in ud and norm(d["choice"]) in ud[d["form"]]
count["all"] = [sum(x) for x in zip(*count.values())]
for k, (n, inud, good) in count.items():
    print(f"   {k:9} {n:5} links, {inud:3} in UD, {good:3} correct = {good / inud:.1%}")
print("  ", KG.load().stats())
