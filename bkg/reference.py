"""How accurate and complete is the graph? Comparison with two references, no LLM.   python -m bkg.reference

1. three roles or one: the same agent with one role alone, or without the LLM (replayed from logs/team.jsonl)
2. coverage: distinct (form, lemma) pairs of the treebank whose form is not the lemma
3. Apertium, a morphological analyser of Breton written by experts, as a lemmatiser on the same splits
4. Apertium as the judge of the agent's links, on far more forms than the treebank has

UD_Breton-KEB was annotated with the help of Apertium, which favours it in 3. Its dictionary (GPL) is downloaded, not
distributed here; no part of the system uses it.
"""
import collections, functools, random, re
import xml.etree.ElementTree as ET
from . import team
from .corpus import DATA, Corpus, _fetch, norm, split
from .evaluate import hints, lemmatise, rules_pred
from .kg import KG

DIX = ("https://raw.githubusercontent.com/apertium/apertium-bre/e69f6b6d049e65cee34be0f380f77ea51e16632b/"
       "apertium-bre.bre.dix")
DEVS, V1 = ("dev", "dev2", "check"), "v3.3-llama8b"


@functools.lru_cache(None)
def apertium():
    """{form: [lemmas]}: every form that the dictionary can produce, the lemmas in the order of the file."""
    _fetch(f"{DATA}/apertium-bre.dix", DIX)
    root = ET.parse(f"{DATA}/apertium-bre.dix").getroot()
    paradigms = {p.get("n"): p for p in root.find("pardefs")}

    def text(node):                                               # <b/> = space, <j/> = join, <s/> = grammatical label
        out = node.text or ""
        for c in node:
            out += {"b": " ", "j": "+", "s": "<>"}.get(c.tag, text(c) if c.tag == "g" else "") + (c.tail or "")
        return out

    def expand(entry):                                            # RL = generation only
        if entry.get("r") == "RL" or entry.get("i") == "yes" or entry.find("re") is not None:
            return []
        out = [("", "")]
        for c in entry:
            pairs = ([(text(c),) * 2] if c.tag == "i" else [(text(c.find("l")), text(c.find("r")))] if c.tag == "p" else
                     paradigm(c.get("n")) if c.tag == "par" else [("", "")])
            out = [(a + l, b + r) for a, b in out for l, r in pairs]
        return out

    @functools.lru_cache(None)
    def paradigm(name):
        return tuple(dict.fromkeys(y for e in paradigms[name] for y in expand(e))) if name in paradigms else ()

    out = collections.defaultdict(dict)
    for section in root.findall("section"):
        for entry in section:
            for form, lemma in expand(entry):
                out[norm(form)][norm(re.sub("<[^>]*>", "", lemma.split("+")[0].replace("#", "")))] = 1
    return {f: list(l) for f, l in out.items()}


def right(predict, splits):
    return [[norm(p) == norm(l) for p, (_, l) in zip(predict([f for f, _ in s]), s)] for sp in splits for s in split(sp)]


def rate(rows):
    return sum(map(sum, rows)) / sum(map(len, rows))


def diff(a, b):
    """Difference in points, with a 95% interval (paired bootstrap over sentences)."""
    random.seed(0)
    d = [(sum(x) - sum(y), len(x)) for x, y in zip(a, b)]
    pts = lambda s: 100 * sum(x for x, _ in s) / sum(n for _, n in s)
    boot = sorted(pts(random.choices(d, k=len(d))) for _ in range(5000))
    return f"{pts(d):+.1f} [{boot[125]:+.1f}, {boot[4875]:+.1f}]"


def lemmas(kg, w):
    return {norm(l) for l, _ in kg.lookup(w)}


def main():
    t = team.Team(Corpus(full=True))
    t.build()
    freq, seed, ap = t.freq, KG.seed(full=True), apertium()
    g = {h: t.graph(h) for h in ("team", "proposer", "verifier", "tools")}

    print("\n1. Three roles or one")
    for name, sps in (("development", DEVS), ("test", ("test",)), ("held", ("held",))):
        ok = {h: right(lambda fs: lemmatise(fs, kg, freq)[0], sps) for h, kg in g.items()}
        print(f"   {name:12}" + "  ".join(f"{h} {rate(o):.1%}" for h, o in ok.items())
              + f"   team - proposer {diff(ok['team'], ok['proposer'])}, proposer - tools {diff(ok['proposer'], ok['tools'])}")

    print("\n2. Distinct (form, lemma) pairs of the treebank, form != lemma: share that the graph links correctly")
    for sp in ("test", "held"):
        pairs = {(norm(f), norm(l)) for s in split(sp) for f, l in s if norm(f) != norm(l)}
        cov = {n: sum(l in lemmas(kg, f) for f, l in pairs) / len(pairs) for n, kg in
               (("seed 1", KG.seed()), ("agent 1", KG.load(V1)), ("seed 2", seed), ("agent 2", g["team"]), ("tools 2", g["tools"]))}
        spot = sum(l in lemmas(g["team"], f) or norm(team.analyse(f, g["team"], freq)) == l for f, l in pairs) / len(pairs)
        print(f"   {sp} ({len(pairs)}): " + ", ".join(f"{n} {c:.1%}" for n, c in cov.items()) + f", agent 2 + unknown words {spot:.1%}")

    print(f"\n3. Apertium as a lemmatiser ({len(ap)} forms)")
    first = lambda fs: [(ap.get(norm(f)) or [norm(f)])[0] for f in fs]
    common = lambda fs: [max(ap.get(norm(f)) or [norm(f)], key=lambda l: freq[l]) for f in fs]
    seeded = lambda fs: [s if s != norm(f) else c for f, s, c in zip(fs, rules_pred(fs, hints(fs, seed)), common(fs))]
    for sp in ("test", "held"):
        ok = {n: right(p, (sp,)) for n, p in (("first lemma", first), ("most frequent lemma", common), ("our seed, then most frequent", seeded),
                                              ("agent 2", lambda fs: lemmatise(fs, g["team"], freq)[0]))}
        print(f"   {sp}: " + ", ".join(f"{n} {rate(o):.1%}" for n, o in ok.items())
              + "\n         minus agent 2: " + ", ".join(f"{n} {diff(o, ok['agent 2'])}" for n, o in list(ok.items())[:3]))

    print("\n4. Links judged by Apertium (right = one of its lemmas for this form)")
    for n, kg in (("agent 1", KG.load(V1)), ("agent 2", g["team"]), ("tools 2", g["tools"])):
        by = collections.defaultdict(lambda: [0, 0])
        links = [(u, v, d["rule"]) for u, v, d in kg.G.edges(data=True) if d["origin"] == "agent"]
        for u, v, r in links:
            for k in ("all", r) if u in ap else ():
                by[k][0] += norm(v) in ap[u]
                by[k][1] += 1
        print(f"   {n}: {len(links)} links, " + ", ".join(f"{k} {a / b:.1%} of {b}" for k, (a, b) in by.items()))
    seen = [w for w in ap if freq[w] >= 3]                        # what the corpus allows to learn
    inflected = [w for w in seen if w not in ap[w]]
    print(f"   {len(seen)} forms of Apertium seen three times or more in the corpus, {len(inflected)} of them never a lemma")
    for n, kg in (("agent 1", KG.load(V1)), ("seed 2", seed), ("agent 2", g["team"]), ("tools 2", g["tools"])):
        linked = [w for w in seen if lemmas(kg, w)]
        good = lambda ws: sum(bool(lemmas(kg, w) & set(ap[w])) for w in ws)
        print(f"   {n}: recall {good(inflected) / len(inflected):.1%}, precision {good(linked) / len(linked):.1%}")


if __name__ == "__main__":
    main()
