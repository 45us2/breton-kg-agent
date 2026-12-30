"""Downstream test: does the graph help Llama 3.1 8B translate Breton into French?

The word list given to the model comes from the Breton-French dictionary of Apertium, which is indexed by lemma: zad is not in it,
tad 'père' is. What changes between the systems is only how each word is turned into the key that is looked up.

  none   the sentence alone
  form   dictionary, looked up with the form as it is written
  rules  dictionary, looked up with the lemma given by the hand-written part of the graph (seed 2)
  tools  dictionary, looked up with the lemma of the graph built without the LLM
  graph  dictionary, looked up with the lemma of the second agent's graph
  gold   dictionary, looked up with the treebank's lemma (upper bound)
  lemmas the lemmas of the second agent's graph, without dictionary

    python -m bkg.translate cover [split ...]     # no API: share of the words that get the right entry
    python -m bkg.translate run <split> [system ...]      # split: test, held, or devs (dev + check + dev2)
    python -m bkg.translate score <split>         # chrF and BLEU, with paired bootstrap intervals

References: the French translations of UD_Breton-KEB. The dictionary (GPL) is downloaded, not distributed here.
"""
import collections, functools, json, os, random, re, sys
from concurrent.futures import ThreadPoolExecutor
from .corpus import DATA, SPLITS, UD_URL, Corpus, _fetch, norm, split
from .evaluate import lemmatise
from .kg import KG
from .llm import LLM

DIX = ("https://raw.githubusercontent.com/apertium/apertium-br-fr/6f0ec11dd0fc85b3078144772f565dd1d76c2dbe/"
       "apertium-br-fr.br-fr.dix")
GRAPHS = {"rules": "seed2", "tools": "team-tools", "graph": "team-llama8b", "lemmas": "team-llama8b"}
SYSTEMS = ("none", "form", "rules", "tools", "graph", "gold", "lemmas")
TASK = ("Traduis cette phrase bretonne en français. Réponds uniquement par la traduction française, sans commentaire ni "
        "explication.\n")
WITH_DICT = ("Un dictionnaire donne le sens de certains mots, sous la forme : mot = lemme : sens possibles. Choisis le sens qui "
             "convient à la phrase.\n")
WITH_LEMMAS = "Voici le lemme de certains mots, sous la forme : mot = lemme.\n"


@functools.lru_cache(None)
def dictionary():
    """{Breton lemma: [French translations]}, single words only, in the order of the file."""
    out = collections.defaultdict(dict)
    clean = lambda x: re.sub(r"<[^>]*>", "", re.sub(r"<b */>", " ", x)).strip()
    text = re.sub(r"<!--.*?-->", "", _fetch(f"{DATA}/apertium-br-fr.dix", DIX), flags=re.S)
    for e in re.findall(r"<e\b.*?</e>", text, re.S):
        m = re.search(r"<l>(.*?)</l>\s*<r>(.*?)</r>", e, re.S)
        br, fr = (clean(m[1]), clean(m[2])) if m else (e_ := clean(e), e_)
        if br and fr and " " not in br and 'r="RL"' not in e.split(">")[0]:       # RL: used from French to Breton only
            out[norm(br)][fr] = 1
    return {k: list(v) for k, v in out.items() if k not in ("prpers", "indirect", "direct")}      # labels of the treebank, not words


def parts(name):
    """"devs" = the three development splits together, on which the prompt was written."""
    return ("dev", "check", "dev2") if name == "devs" else (name,)


def references(name):
    blocks = _fetch(f"{DATA}/br_keb-ud-test.conllu", UD_URL).strip().split("\n\n")
    return [(re.search(r"# text = (.+)", x)[1].strip(), [r.strip() for r in re.findall(r"# text\[fra\] = (.+)", x)]) 
            for p in parts(name) for x in blocks[slice(*SPLITS[p])]]


def keys(system, name):
    """For each sentence, the (form, key looked up in the dictionary) pairs."""
    part = [s for p in parts(name) for s in split(p)]
    if system in ("form", "gold"):
        return [[(f, norm(f if system == "form" else g)) for f, g in s] for s in part]
    kg, freq = KG.load(GRAPHS[system]), Corpus(full=True).freq
    forms = [[f for f, _ in s] for s in part]
    return [list(zip(s, lemmatise(s, kg, freq)[0])) for s in forms]


def entries(pairs, dic):
    """One line per word that has an entry; three translations at most."""
    seen = dict.fromkeys((norm(f), l) for f, l in pairs if l in dic)
    return "".join(f"- {f} = {l} : {', '.join(dic[l][:3])}\n" for f, l in seen)


def prompt(text, system, pairs):
    if system == "none":
        return f"{TASK}\nPhrase : {text}"
    if system == "lemmas":
        lines = "".join(f"- {f} = {l}\n" for f, l in dict.fromkeys((norm(f), l) for f, l in pairs)
                        if f != l and l not in ("prpers", "indirect", "direct"))
        return f"{TASK}{WITH_LEMMAS * bool(lines)}{lines}\nPhrase : {text}"
    lines = entries(pairs, dictionary())
    return f"{TASK}{WITH_DICT * bool(lines)}{lines}\nPhrase : {text}"


def cover(names):
    """Share of the words (whose gold lemma is in the dictionary) that get the entry of their gold lemma."""
    dic = dictionary()
    print(f"{len(dic)} dictionary lemmas\n{'':8}" + "".join(f"{n:>22}" for n in names) + "   (all words, then form != lemma)")
    for s in ("form", "rules", "tools", "graph"):
        row = ""
        for n in names:
            w = [(norm(f), k, g) for a, b in zip(keys(s, n), keys("gold", n)) for (f, k), (_, g) in zip(a, b) if g in dic]
            hard = [x for x in w if x[0] != x[2]]
            row += "".join(f"{sum(k == g for _, k, g in x) / len(x):>8.1%}" for x in (w, hard)) + f" ({len(hard)})"
        print(f"{s:8}{row}")


def run(name, systems):
    from sacrebleu.metrics import CHRF  # noqa: F401 (fails here, before any request, if sacrebleu is not installed)
    llm, refs = LLM(replay=True), references(name)
    os.makedirs("results", exist_ok=True)
    for s in systems:
        pairs = keys(s, name) if s != "none" else [None] * len(refs)
        ps = [prompt(t, s, p) for (t, _), p in zip(refs, pairs)]
        with ThreadPoolExecutor(8) as pool:
            hyp = [(o.strip().split("\n") or [""])[0].strip(' "«»') for o in pool.map(lambda p: llm.ask(p, 200), ps)]
        with open(f"results/translate_{name}_{s}.json", "w", encoding="utf-8") as f:
            json.dump([{"br": t, "refs": r, "hyp": h} for (t, r), h in zip(refs, hyp)], f, ensure_ascii=False, indent=0)
        print(f"translation {name}/{s}: {len(hyp)} sentences", flush=True)
    score(name)


def score(name):
    from sacrebleu.metrics import BLEU, CHRF
    data = {s: json.load(open(p, encoding="utf-8")) for s in SYSTEMS if os.path.exists(p := f"results/translate_{name}_{s}.json")}
    chrf, bleu = CHRF(), BLEU(effective_order=True)
    stats = {}
    print(f"\n{name}{'':6}chrF   BLEU")
    for s, d in data.items():
        k = max(len(x["refs"]) for x in d)
        refs = [[(x["refs"] + [None] * k)[i] for x in d] for i in range(k)]
        hyp = [x["hyp"] for x in d]
        print(f"{s:8}{chrf.corpus_score(hyp, refs).score:6.1f} {bleu.corpus_score(hyp, refs).score:6.1f}")
        stats[s] = chrf._extract_corpus_statistics(hyp, refs)
    total = lambda s, idx: chrf._compute_f_score([sum(c) for c in zip(*(stats[s][i] for i in idx))])
    for a, b in (("form", "none"), ("lemmas", "none"), ("graph", "none"), ("graph", "form"), ("graph", "rules"), ("graph", "tools"),
                 ("gold", "graph")):
        if a in stats and b in stats:
            random.seed(0)
            n = range(len(stats[a]))
            boot = sorted(total(a, i) - total(b, i) for i in (random.choices(n, k=len(n)) for _ in range(2000)))
            print(f"  {a} - {b}: {total(a, n) - total(b, n):+.1f} chrF [{boot[50]:+.1f}, {boot[1950]:+.1f}]")


if __name__ == "__main__":
    what, args = (sys.argv + ["cover"])[1], sys.argv[2:]
    if what == "cover":
        cover(args or list(SPLITS))
    elif what == "run":
        run(args[0], args[1:] or SYSTEMS)
    else:
        score(args[0])
