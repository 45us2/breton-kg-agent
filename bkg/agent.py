"""Agent loop: mines frequent corpus words, proposes infinitives with the tools, lets the LLM choose,
accepts only corpus-attested choices, writes them to the KG and logs every decision.
Resumable: decisions already in logs/agent_log_<tag>.jsonl are replayed, not asked again.

    python -m bkg.agent --n 3000 --version v3.3 --tag v3.3-llama8b --base v3.2-llama8b
"""
import argparse, json, os
from .corpus import Corpus
from .kg import KG
from .llm import LOG, LLM, parse_json
from .rules import VERB_ENDS
from .tools import demutate, related, strip_suffix, verb_candidates

PROMPTS = {
    # v2: choose among tool candidates only
    "v2": ("Tu construis un lexique morphologique du breton. Pour chaque forme, choisis parmi ses candidats l'infinitif "
           "dont elle est une forme conjuguée ou un participe, ou null si ce n'est pas une forme verbale (nom, adjectif...). "
           "Réponds uniquement par un objet JSON {forme: infinitif ou null}.\n"),
    # v2.1: candidates are only suggestions; the lemma must be an infinitive; corpus check instead of candidate check
    "v2.1": ("Tu construis un lexique morphologique du breton. Pour chaque forme, donne son lemme selon les conventions "
             "Universal Dependencies : l'infinitif si c'est une forme verbale (participe en -et, passé en -as, futur en -o...). "
             "Les infinitifs bretons finissent souvent par -añ, -iñ, -at, -out, -al, -el, -ezh, ou n'ont pas de suffixe "
             "(lenn, kas, goulenn). Les candidats viennent d'un outil automatique et peuvent tous être faux : donne un autre "
             "infinitif si tu le connais (par exemple savet -> sevel, roet -> reiñ). Ne donne jamais un nom ni un radical qui "
             "n'est pas un infinitif. Réponds null si la forme n'est pas verbale (nom, adjectif, nom propre, mot-outil). "
             "Réponds uniquement par un objet JSON {forme: lemme ou null}.\n"),
}
# v3.3 adds a pass on plurals
PROMPT_PLUR = ("Tu construis un lexique morphologique du breton. Pour chaque forme ci-dessous, si c'est un nom au pluriel "
               "(pluriels en -où, -ioù, -ed, -ien...), donne son singulier, qui est son lemme selon les conventions "
               "Universal Dependencies ; si la forme commence aussi par une mutation, donne le singulier non muté. Les "
               "candidats sont des singuliers possibles trouvés par un outil. Réponds null si ce n'est pas un pluriel ou "
               "si tu n'es pas sûr. Réponds uniquement par un objet JSON {forme: lemme ou null}.\n")

# v3 adds a second pass on initial consonant mutations
PROMPT_MUT = ("Tu construis un lexique morphologique du breton. Chaque forme ci-dessous commence peut-être par une mutation "
              "consonantique (douce, spirante, dure ou mixte : k->g, t->d, p->b, g->c'h, gw->w, d->z, b->v, m->v, k->c'h, "
              "t->z, p->f...). Pour chaque forme, donne son lemme selon les conventions Universal Dependencies : la forme non "
              "mutée, et en plus l'infinitif si c'est un verbe ou le singulier si c'est un pluriel. Les candidats sont les "
              "radicaux possibles trouvés par un outil. Réponds null si la forme n'est pas mutée ou si tu n'es pas sûr. "
              "Réponds uniquement par un objet JSON {forme: lemme ou null}.\n")


def _pass(kg, corpus, llm, todo, cands_of, prompt, strict, log, name, batch=50, retry_missing=False):
    for k in range(0, len(todo), batch):
        cands = {w: c for w in todo[k:k + batch] if (c := cands_of(w))}
        if not cands:
            continue
        ask = lambda c: parse_json(llm.ask(prompt + json.dumps(c, ensure_ascii=False), max_tokens=4000))
        dec = ask(cands)
        if len(cands) >= 10 and not any(dec.values()):  # lazy answer (all null): ask once more
            dec = ask(cands)
        missing = {w: c for w, c in cands.items() if w not in dec}
        if missing and retry_missing:                     # words left out of the answer: ask once more
            dec.update({w: l for w, l in ask(missing).items() if w in missing})
        for w in cands:                                    # log every word, so a rerun never asks it again
            dec.setdefault(w, None)
        for w, lem in dec.items():
            if w not in cands:
                continue
            if strict:                                   # v2: a corpus-attested tool candidate
                accepted = lem in cands.get(w, [])
            else:                                        # v2.1+: the lemma itself is attested in the corpus
                accepted = isinstance(lem, str) and lem.lower() != w and corpus.freq[lem.lower()] >= 2
                if name == "plural":                     # v3.3: and it shares the stem of the form
                    accepted = accepted and related(w, lem, corpus.freq)
            if accepted:
                kg.add(w, lem.lower(), {"mutation": "mutation", "plural": "pluriel"}.get(name, "flexion verbale"), "agent")
            log.write(json.dumps({"form": w, "candidates": cands.get(w), "choice": lem, "accepted": accepted,
                                  "pass": name, "model": llm.model}, ensure_ascii=False) + "\n")
        print(f"{name}: {min(k + batch, len(todo))}/{len(todo)} words — {kg.stats()['edges_by_origin'].get('agent', 0)} agent links")


def mutation_candidates(w, freq, hard=True):
    """Radicals of a possibly mutated form that the corpus attests more often than the form itself.
    hard=False leaves out hard mutation (provection: b->p, d->t, g->k), which is rare and made the agent
    "demutate" radical words in the wrong direction (penn -> benn, tud -> dud) in v3."""
    out = []
    for r, rule, n in demutate(w, freq)[1:]:
        if not hard and rule == "dure":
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


def mine(kg, corpus, llm, n=400, batch=50, min_freq=5, version="v2", tag=None,
         n_mut=1500, base=None):
    tag = tag or version
    path = f"{LOG}/agent_log_{tag}.jsonl"
    done = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()] if os.path.exists(path) else []
    if base:                                             # start from an earlier graph: replay its log first
        done = [json.loads(l) for l in open(f"{LOG}/agent_log_{base}.jsonl", encoding="utf-8") if l.strip()] + done
    start = set(kg.G)                                    # before the replay, so a rerun sees the same list of verb forms
    for d in done:                                       # replay earlier decisions
        if d["accepted"]:
            kg.add(d["form"], d["choice"].lower(), {"mutation": "mutation", "plural": "pluriel"}.get(d.get("pass"), "flexion verbale"), "agent")
    seen = {(d.get("pass", "verbs"), d["form"]) for d in done}
    freq = corpus.freq
    min_freq = 2 if version in ("v3", "v3.1", "v3.2", "v3.3") else min_freq                # v3 also covers rarer forms
    verbs = [w for w, c in freq.most_common() if c >= min_freq and w not in start and w.endswith(VERB_ENDS)][:n]
    verbs = [w for w in verbs if ("verbs", w) not in seen and verb_candidates(w, freq)]
    print(f"{len(done)} decisions replayed, {len(verbs)} verb forms to go")
    with open(path, "a", encoding="utf-8") as log:
        retry = version in ("v3.2", "v3.3")          # words missing from an answer are asked again, then logged
        if version != "v3.3" or not base:            # v3.3 on top of v3.2 only adds the plural pass
            _pass(kg, corpus, llm, verbs, lambda w: verb_candidates(w, freq), PROMPTS["v2" if version == "v2" else "v2.1"],
                  version == "v2", log, "verbs", batch, retry)
        if version in ("v3", "v3.1", "v3.2") or (version == "v3.3" and not base):
            hard = version == "v3"
            muts = [w for w, c in freq.most_common() if c >= 3 and w not in kg.G and ("mutation", w) not in seen
                    and mutation_candidates(w, freq, hard)][:n_mut]
            print(f"{len(muts)} possibly mutated forms to go")
            _pass(kg, corpus, llm, muts, lambda w: mutation_candidates(w, freq, hard), PROMPT_MUT, False, log, "mutation", batch,
                  retry)
        if version == "v3.3":
            plur = [w for w, c in freq.most_common() if c >= 2 and w not in kg.G and ("plural", w) not in seen
                    and plural_candidates(w, freq)]
            print(f"{len(plur)} possible plurals to go")
            _pass(kg, corpus, llm, plur, lambda w: plural_candidates(w, freq), PROMPT_PLUR, False, log, "plural", batch, retry)
    return kg


def without_llm(version, freq):
    """Ablation: the forms and candidates that the agent saw, but the most frequent candidate is taken instead of the
    LLM's answer. The difference with the agent graph is what the LLM adds to the tools."""
    kg = KG.seed()
    for tag in dict.fromkeys((version.replace("v3.3", "v3.2"), version)):       # v3.3 only logs its plural pass
        for d in map(json.loads, filter(str.strip, open(f"{LOG}/agent_log_{tag}.jsonl", encoding="utf-8"))):
            cands = [c for c in d["candidates"] or [] if c != d["form"]]
            if cands and not kg.lookup(d["form"]):
                kg.add(d["form"], max(cands, key=lambda c: freq[c]), d["pass"], "tools")
    return kg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--version", choices=["v2", "v2.1", "v3", "v3.1", "v3.2", "v3.3"], default="v3.3")
    ap.add_argument("--base", help="tag of an earlier graph to start from, e.g. v3.2-llama8b")
    ap.add_argument("--tag", help="name of the graph and its log, e.g. v2.1-qwen (default: the version)")
    a = ap.parse_args()
    kg = mine(KG.seed(), Corpus(), LLM(), n=a.n, version=a.version, tag=a.tag, base=a.base)
    kg.save(a.tag or a.version)
    print(kg.stats())
