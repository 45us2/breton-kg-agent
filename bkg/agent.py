"""First agent, one role: the tools give candidate lemmas for each form, the LLM answers with a lemma or null, and a link enters
the graph only if its lemma is attested in the corpus. Three passes: verb forms, mutated forms, plurals.

    python -m bkg.agent        # builds graph v3.3-llama8b; decisions already in logs/ are replayed, not asked again
"""
import json, os
from .corpus import Corpus
from .kg import KG
from .llm import LOG, LLM, parse_json
from .rules import VERB_ENDS
from .tools import demutate, related, strip_suffix, verb_candidates

TAG = "v3.3-llama8b"
LOGS = ("v3.2-llama8b", TAG)                  # the plural pass was added last, in a log of its own
MAX = {"verbs": 3000, "mutation": 1500, "plural": None}
RULE = {"verbs": "flexion verbale", "mutation": "mutation", "plural": "pluriel"}
PROMPT_VERB = ("Tu construis un lexique morphologique du breton. Pour chaque forme, donne son lemme selon les conventions "
              "Universal Dependencies : l'infinitif si c'est une forme verbale (participe en -et, passé en -as, futur en -o...). "
              "Les infinitifs bretons finissent souvent par -añ, -iñ, -at, -out, -al, -el, -ezh, ou n'ont pas de suffixe "
              "(lenn, kas, goulenn). Les candidats viennent d'un outil automatique et peuvent tous être faux : donne un autre "
              "infinitif si tu le connais (par exemple savet -> sevel, roet -> reiñ). Ne donne jamais un nom ni un radical qui "
              "n'est pas un infinitif. Réponds null si la forme n'est pas verbale (nom, adjectif, nom propre, mot-outil). "
              "Réponds uniquement par un objet JSON {forme: lemme ou null}.\n")
PROMPT_MUT = ("Tu construis un lexique morphologique du breton. Chaque forme ci-dessous commence peut-être par une mutation "
              "consonantique (douce, spirante, dure ou mixte : k->g, t->d, p->b, g->c'h, gw->w, d->z, b->v, m->v, k->c'h, "
              "t->z, p->f...). Pour chaque forme, donne son lemme selon les conventions Universal Dependencies : la forme non "
              "mutée, et en plus l'infinitif si c'est un verbe ou le singulier si c'est un pluriel. Les candidats sont les "
              "radicaux possibles trouvés par un outil. Réponds null si la forme n'est pas mutée ou si tu n'es pas sûr. "
              "Réponds uniquement par un objet JSON {forme: lemme ou null}.\n")
PROMPT_PLUR = ("Tu construis un lexique morphologique du breton. Pour chaque forme ci-dessous, si c'est un nom au pluriel "
               "(pluriels en -où, -ioù, -ed, -ien...), donne son singulier, qui est son lemme selon les conventions "
               "Universal Dependencies ; si la forme commence aussi par une mutation, donne le singulier non muté. Les "
               "candidats sont des singuliers possibles trouvés par un outil. Réponds null si ce n'est pas un pluriel ou "
               "si tu n'es pas sûr. Réponds uniquement par un objet JSON {forme: lemme ou null}.\n")


def log_of(tag):
    path = f"{LOG}/agent_log_{tag}.jsonl"
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()] if os.path.exists(path) else []


def ask_all(kg, corpus, llm, todo, cands_of, prompt, log, name, batch=50):
    for k in range(0, len(todo), batch):
        cands = {w: c for w in todo[k:k + batch] if (c := cands_of(w))}
        if not cands:
            continue
        ask = lambda c: parse_json(llm.ask(prompt + json.dumps(c, ensure_ascii=False), max_tokens=4000))
        dec = ask(cands)
        if len(cands) >= 10 and not any(dec.values()):  # lazy answer (all null): ask once more
            dec = ask(cands)
        missing = {w: c for w, c in cands.items() if w not in dec}
        if missing:                                       # words left out of the answer: ask once more
            dec.update({w: l for w, l in ask(missing).items() if w in missing})
        for w in cands:                                    # log every word, so a rerun never asks it again
            dec.setdefault(w, None)
        for w, lem in dec.items():
            if w not in cands:
                continue
            accepted = isinstance(lem, str) and lem.lower() != w and corpus.freq[lem.lower()] >= 2       # attested lemma
            if name == "plural":                         # and it shares the stem of the form
                accepted = accepted and related(w, lem, corpus.freq)
            if accepted:
                kg.add(w, lem.lower(), RULE[name], "agent")
            log.write(json.dumps({"form": w, "candidates": cands.get(w), "choice": lem, "accepted": accepted,
                                  "pass": name, "model": llm.model}, ensure_ascii=False) + "\n")
        print(f"{name}: {min(k + batch, len(todo))}/{len(todo)} words — {kg.stats()['edges_by_origin'].get('agent', 0)} agent links")


def mutation_candidates(w, freq):
    """Radicals of a possibly mutated form that the corpus attests more often than the form itself. Hard mutation (b->p, d->t,
    g->k) is left out: it is rare, and it made the agent work in the wrong direction (penn -> benn, tud -> dud)."""
    out = []
    for r, rule, n in demutate(w, freq)[1:]:
        if rule == "dure":
            continue
        if n >= 2 and n > freq[w]:
            out += [r] + verb_candidates(r, freq)
    return [c for c in dict.fromkeys(out) if c != w][:5]


def plural_candidates(w, freq):
    """Singulars of a possible plural (suffix removed, then demutated), attested in the corpus."""
    out = []
    for base, _, n in strip_suffix(w, freq):
        out += [r for r, _, m in demutate(base, freq) if m >= 2]
    return [c for c in dict.fromkeys(out) if c != w][:5]


def build(kg, corpus, llm):
    freq, start = corpus.freq, set(kg.G)
    done = [d for tag in LOGS for d in log_of(tag)]
    for d in done:
        if d["accepted"]:
            kg.add(d["form"], d["choice"].lower(), RULE[d["pass"]], "agent")
    seen = {(d["pass"], d["form"]) for d in done}
    frequent = [w for w, c in freq.most_common() if c >= 2]
    verbs = [w for w in frequent if w not in start and w.endswith(VERB_ENDS)][:MAX["verbs"]]
    passes = [("verbs", PROMPT_VERB, verb_candidates, lambda: verbs),
              ("mutation", PROMPT_MUT, mutation_candidates, lambda: [w for w in frequent if freq[w] >= 3 and w not in kg.G]),
              ("plural", PROMPT_PLUR, plural_candidates, lambda: [w for w in frequent if w not in kg.G])]
    with open(f"{LOG}/agent_log_{TAG}.jsonl", "a", encoding="utf-8") as log:
        for name, prompt, candidates, forms in passes:
            left = MAX[name] and MAX[name] - sum(p == name for p, _ in seen)
            todo = [w for w in forms() if (name, w) not in seen and candidates(w, freq)][:left]
            print(f"{name}: {sum(p == name for p, _ in seen)} decisions replayed, {len(todo)} forms to go")
            ask_all(kg, corpus, llm, todo, lambda w: candidates(w, freq), prompt, log, name)
    return kg


def without_llm(freq):
    """Ablation: the forms and candidates that the agent saw, but the most frequent candidate is taken instead of the
    LLM's answer. The difference with the agent graph is what the LLM adds to the tools."""
    kg = KG.seed()
    for d in [d for tag in LOGS for d in log_of(tag)]:
        cands = [c for c in d["candidates"] or [] if c != d["form"]]
        if cands and not kg.lookup(d["form"]):
            kg.add(d["form"], max(cands, key=lambda c: freq[c]), d["pass"], "tools")
    return kg


if __name__ == "__main__":
    kg = build(KG.seed(), Corpus(), LLM(replay=True))
    kg.save(TAG)
    print(kg.stats())
