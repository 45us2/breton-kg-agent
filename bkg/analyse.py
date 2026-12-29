"""Tables of the report that go beyond accuracy; reads results/, data/ and logs/, no LLM.   python -m bkg.analyse

1. test accuracy by word type  2. paired bootstrap over sentences  3. what the agent's links fix and break
4. intrinsic precision of the agent's links, on the forms that also occur in UD
"""
import collections, json, os, random
from .corpus import SPLITS, norm, split
from .kg import KG
from .llm import LOG

V1, V2 = "v3.3-llama8b", "team-llama8b"                              # graphs of the first and of the second agent
CONV = {"an", "un", "ne", "da", "prpers", "indirect", "direct"}     # gold lemmas that are treebank conventions
SYSTEMS = {"copy": None, "Llama zero-shot": "baseline@llama-3.1-8b-instruct", "Llama 1 sent./request": "baseline@llama-3.1-8b-instruct-bs1",
           "Llama + conventions": "baseline-conv@llama-3.1-8b-instruct-bs1", "seed graph": "rules-seed",
           "tools of agent 1": f"tools-{V1}", "v1": "v1@llama-3.1-8b-instruct", "agent 1 (v3.3)": f"rules-{V1}", "v4": f"v4-{V1}@llama-3.1-8b-instruct",
           "seed 2": "rules-seed2-graphonly", "seed 2 + unknown": "rules-seed2", "tools of agent 2": "rules-team-tools",
           "agent 2, graph only": f"rules-{V2}-graphonly", "agent 2": f"rules-{V2}",
           "GPT-5": "baseline@gpt-5", "GPT-5 + conventions": "baseline-conv@gpt-5"}


def load(name, split_name="test"):
    path = f"results/{split_name}_{name}.json"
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


def compare(a, b, ok):
    if a in ok and b in ok:
        random.seed(0)
        d = [(sum(x) - sum(y), len(x)) for x, y in zip(ok[a], ok[b])]
        pts = lambda s: 100 * sum(x for x, _ in s) / sum(n for _, n in s)
        boot = sorted(pts(random.choices(d, k=len(d))) for _ in range(5000))
        both = [(x, y) for u, v in zip(ok[a], ok[b]) for x, y in zip(u, v)]
        print(f"   {a} - {b}: {pts(d):+.1f} [{boot[125]:+.1f}, {boot[4875]:+.1f}], "
              f"{sum(x > y for x, y in both)} words fixed, {sum(x < y for x, y in both)} broken")


PAIRS = [("agent 1 (v3.3)", "seed graph"), ("agent 1 (v3.3)", "tools of agent 1"), ("agent 2", "agent 1 (v3.3)"),
         ("agent 2", "tools of agent 2"), ("tools of agent 2", "seed 2 + unknown"), ("agent 2", "seed 2 + unknown"),
         ("agent 2", "agent 2, graph only"), ("seed 2", "seed graph")]
for a, b in [("seed graph", "copy"), ("Llama zero-shot", "copy"), ("Llama 1 sent./request", "copy"), ("v4", "agent 1 (v3.3)")] + PAIRS + [
        ("GPT-5", "agent 1 (v3.3)"), ("GPT-5", "agent 2"), ("GPT-5 + conventions", "agent 2")]:
    compare(a, b, ok)
print("   Held split")
held = split("held")
ok_held = {k: [[norm(p) == norm(g) for p, (_, g) in zip(ps, s)] for ps, s in zip(P, held)]
           for k, v in SYSTEMS.items() if v and (P := load(v, "held"))}
for k, O in ok_held.items():
    print(f"   {k:24}{sum(map(sum, O)) / sum(map(len, O)):.1%}")
for a, b in PAIRS:
    compare(a, b, ok_held)

print("\n3. Links of agent 1 on test")
cells = [(norm(f), norm(g), p, x, y) for s, P, X, Y in zip(gold, preds["agent 1 (v3.3)"], ok["seed graph"], ok["agent 1 (v3.3)"])
         for (f, g), p, x, y in zip(s, P, X, Y)]
broken = collections.Counter(f"{f} -> {p} ({g})" for f, g, p, x, y in cells if x and not y)
print(f"   fixed: {sum(y and not x for *_, x, y in cells)}, broken: {sum(broken.values())}, e.g. {[b for b, _ in broken.most_common(8)]}")

print("\n4. Precision of the links whose form occurs in UD (lemma = one of its gold lemmas)")
ud = collections.defaultdict(set)
for sp in SPLITS:
    for s in split(sp):
        for f, g in s:
            ud[norm(f)].add(norm(g))
count = collections.defaultdict(lambda: [0, 0, 0])
for tag in (V1.replace("v3.3", "v3.2"), V1):
    for d in map(json.loads, filter(str.strip, open(f"{LOG}/agent_log_{tag}.jsonl", encoding="utf-8"))):
        if d["accepted"]:
            c = count[d["pass"]]
            c[0] += 1
            c[1] += d["form"] in ud
            c[2] += d["form"] in ud and norm(d["choice"]) in ud[d["form"]]
count["agent 1"] = [sum(x) for x in zip(*count.values())]
for name, tag in (("agent 2", V2), ("tools 2", "team-tools")):
    links = [(u, v) for u, v, d in KG.load(tag).G.edges(data=True) if d["origin"] == "agent"]
    count[name] = [len(links), sum(u in ud for u, _ in links), sum(v in ud[u] for u, v in links if u in ud)]
for k, (n, inud, good) in count.items():
    print(f"   {k:9} {n:5} links, {inud:3} in UD, {good:3} correct = {good / inud:.1%}")
print("  ", KG.load().stats())
