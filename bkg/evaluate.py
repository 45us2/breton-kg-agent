"""Lemmatisation systems and evaluation on UD_Breton-KEB splits.

    python -m bkg.evaluate --system rules --split check               # no API
    python -m bkg.evaluate --system rules --split test --kg seed      # hand-written rules only
    python -m bkg.evaluate --system baseline --split dev --bs 1

Systems:
  copy           the form itself, lower-cased (floor)
  baseline       zero-shot LLM
  baseline-conv  zero-shot LLM told the treebank's lemma conventions, as the seed graph is
  rules          graph alone, no LLM
  tools          ablation: the agent graph rebuilt without the LLM (most frequent candidate of the tools)
  v1             LLM + seed graph; v2: LLM + agent graph + tool candidates; v3: LLM + agent graph
                 (all three keep a unique graph lemma as is)
  v4             agent graph; the LLM is asked only about the words the graph does not settle, by number, and its
                 answer is checked against the corpus and the form's stem
  react          agent graph; for each other word, the LLM chooses its own tools through MCP (bkg/react.py)
A sentence whose answer has the wrong length falls back to the forms themselves; their number is printed.
"""
import argparse, csv, json, os, time
from .agent import without_llm
from .corpus import Corpus, norm, split
from .kg import DEFAULT, KG
from .llm import LLM, parse_json
from .tools import demutate, related, verb_candidates

FALLBACK = []                                            # sentences whose answer could not be aligned
HINT_TXT = ("Pour chaque mot, un graphe morphologique et des outils proposent des lemmes possibles ; ce sont des indices, "
            "pas des certitudes. « ? » = aucun indice : utilise tes connaissances, et si le mot n'est pas fléchi, "
            "recopie-le en minuscules. ")


CONV_TXT = ("Conventions de ce corpus : articles ar, al, an, 'r → an ; ur, ul, un → un ; n' → ne ; d' → da ; pronom personnel "
            "sujet (me, te, eñ, ni, c'hwi) → prpers ; les prépositions conjuguées sont coupées en deux mots, la préposition "
            "(d, de, dezh → da) et sa terminaison personnelle (in, it, añ, i, omp, oc'h, o) → indirect. ")


def hints(forms, kg, freq=None):
    """Per word: KG candidates, plus tool candidates for words unknown to the KG (v2, when freq is given)."""
    out = []
    for i, f in enumerate(forms):
        kg_c = kg.lookup(f, forms[i - 1] if i else "", forms[i + 1] if i + 1 < len(forms) else "")
        tools = [] if kg_c or freq is None else [(c, "infinitif candidat") for c in verb_candidates(f, freq)] + \
            [(r, f"radical si mutation {m}") for r, m, n in demutate(f, freq)[1:] if n >= 2]
        out.append({"kg": kg_c, "tools": tools})
    return out


def with_unknown(forms, pred, kg, freq):
    """Second agent: a form that the graph leaves as it is and that the agent never examined is analysed on the spot."""
    from .team import analyse
    return [analyse(norm(f), kg, freq) if p == norm(f) else p for f, p in zip(forms, pred)]


def rules_pred(forms, h):
    return [x["kg"][0][0] if len({l for l, _ in x["kg"]}) == 1 else norm(f) for f, x in zip(forms, h)]


def lemmatise(chunk, llm, kg=None, freq=None, conv=False):
    """Lemmatises a batch of sentences in one LLM call. Returns [(pred, hints)]."""
    H = [hints([f for f, _ in s], kg, freq) if kg else None for s in chunk]
    if llm is None:
        P = [rules_pred([f for f, _ in s], h) if h else [norm(f) for f, _ in s] for s, h in zip(chunk, H)]
        return [(with_unknown([f for f, _ in s], p, kg, freq) if freq else p, h) for s, p, h in zip(chunk, P, H)]
    blocks = []
    for j, (s, h) in enumerate(zip(chunk, H), 1):
        forms = [f for f, _ in s]
        body = ("\n".join(f"{f}: " + (", ".join(f"{l} ({r})" for l, r in x["kg"] + x["tools"]) or "?") for f, x in zip(forms, h))
                if h else json.dumps(forms, ensure_ascii=False))
        blocks.append(f"Phrase {j} ({len(forms)} mots) :\n{body}")
    res = parse_json(llm.ask("Lemmatise ces phrases bretonnes selon les conventions Universal Dependencies. "
                             + (HINT_TXT if kg else "") + (CONV_TXT if conv else "") + "Réponds uniquement par un objet JSON "
                             '{"1": [lemmes de la phrase 1, même ordre, même longueur], "2": [...], ...}.\n\n'
                             + "\n\n".join(blocks)))
    out = []
    for j, (s, h) in enumerate(zip(chunk, H), 1):
        forms = [f for f, _ in s]
        pred = res.get(str(j), [])
        if not isinstance(pred, list) or len(pred) != len(forms):
            FALLBACK.append(j)
            pred = [norm(f) for f in forms]              # misaligned answer
        if h:                                            # hybrid: a unique KG lemma is taken as is
            pred = [x["kg"][0][0] if len({l for l, _ in x["kg"]}) == 1 else p for p, x in zip(pred, h)]
        out.append((pred, h))
    return out


PROMPT_V4 = ("Voici des phrases bretonnes. Pour chaque mot numéroté entre crochets, donne son lemme selon les conventions "
             "Universal Dependencies : l'infinitif pour un verbe, le singulier pour un nom, la forme non mutée. Les phrases "
             "entières servent de contexte. Si le mot n'est pas fléchi, recopie-le en minuscules. Les indices viennent d'un "
             "graphe morphologique et peuvent être incomplets. Réponds uniquement par un objet JSON {\"numéro\": \"lemme\"}.\n\n")


def lemmatise_targeted(chunk, llm, kg, freq):
    """v4: the graph lemmatises what it knows unambiguously; the LLM is asked only about the other words, by number
    (no list to keep aligned), and its answer is kept only if it is the form itself, or if the corpus attests it and
    it shares the start of the form (see related)."""
    H, preds, ask, blocks, k = [], [], {}, [], 0
    for j, s in enumerate(chunk, 1):
        forms = [f for f, _ in s]
        h = hints(forms, kg)
        pred = [x["kg"][0][0] if len({l for l, _ in x["kg"]}) == 1 else None for x in h]
        lines = []
        for i, (f, x, p) in enumerate(zip(forms, h, pred)):
            if p is None:
                k += 1
                ask[str(k)] = (j - 1, i, f)
                lines.append(f"  [{k}] {f}" + (" (indices : " + ", ".join(l for l, _ in x["kg"]) + ")" if x["kg"] else ""))
        if lines:
            blocks.append(f"Phrase {j} : {' '.join(forms)}\n" + "\n".join(lines))
        H.append(h); preds.append(pred)
    res = parse_json(llm.ask(PROMPT_V4 + "\n\n".join(blocks))) if blocks else {}
    for key, (j, i, f) in ask.items():
        lem = res.get(key)
        ok = isinstance(lem, str) and lem.strip() and (norm(lem) == norm(f) or (freq[norm(lem)] > 0 and related(f, lem, freq)))
        preds[j][i] = norm(lem) if ok else norm(f)
    return list(zip(preds, H))


def lemmatise_react(part, llm, kg, kg_version):
    """The graph first; each word it does not settle goes to the ReAct agent."""
    from .react import solve_all
    H = [hints([f for f, _ in s], kg) for s in part]
    todo = [(i, j) for i, h in enumerate(H) for j, x in enumerate(h) if len({l for l, _ in x["kg"]}) != 1]
    preds = [rules_pred([f for f, _ in s], h) for s, h in zip(part, H)]
    print(f"react: {len(todo)} words not settled by the graph", flush=True)
    for (i, j), (lemma, _) in zip(todo, solve_all([(part[i][j][0], " ".join(f for f, _ in part[i])) for i, j in todo], llm, kg_version)):
        preds[i][j] = lemma
    return list(zip(preds, H))


def evaluate(system, split_name, bs=15, kg_version=DEFAULT, unknown=True):
    part = split(split_name)
    llm = None if system in ("copy", "rules", "tools") else LLM()
    no_kg = system in ("copy", "baseline", "baseline-conv")
    kg = (None if no_kg else KG.seed() if system == "v1" else without_llm(kg_version, Corpus().freq) if system == "tools"
          else KG.load(kg_version))
    spot = system == "rules" and unknown and (kg_version == "seed2" or "examined" in kg.G.graph)       # second agent only
    freq = Corpus(full=spot).freq if spot or system in ("v2", "v4") else None
    name = (system if no_kg or system == "v1" else f"{system}-{kg_version}" + ("" if spot or not kg_version.startswith(("team", "seed2")) else "-graphonly")) + (f"@{llm.model.split('/')[-1]}" if llm else "")
    name += f"-bs{bs}" if llm and bs != 15 else ""       # 15 sentences per request unless the name says otherwise
    ok = total = 0
    logs = []
    react = lemmatise_react(part, llm, kg, kg_version) if system == "react" else None
    for k in range(0, len(part), bs):
        chunk = part[k:k + bs]
        out = react[k:k + bs] if react else lemmatise_targeted(chunk, llm, kg, freq) if system == "v4" else lemmatise(chunk, llm, kg, freq, system == "baseline-conv")
        for s, (pred, h) in zip(chunk, out):
            gold = [g for _, g in s]
            ok += sum(norm(p) == norm(g) for g, p in zip(gold, pred))
            total += len(s)
            logs.append({"forms": [f for f, _ in s], "gold": gold, "pred": pred, "hints": h})
        print(f"{system}/{split_name}: {min(k + bs, len(part))}/{len(part)} sentences — {ok / total:.1%}")
    os.makedirs("results", exist_ok=True)
    json.dump(logs, open(f"results/{split_name}_{name}.json", "w", encoding="utf-8"), ensure_ascii=False)
    new = not os.path.exists("results/summary.csv")
    with open("results/summary.csv", "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "system", "split", "model", "accuracy", "correct", "words"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M"), name, split_name, llm.model if llm else "-", round(ok / total, 4), ok, total])
    print(f"{name}/{split_name}: {ok / total:.1%} ({ok}/{total})"
          + (f", {len(FALLBACK)} misaligned sentences replaced by their forms" if FALLBACK else ""))
    return ok / total


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["copy", "baseline", "baseline-conv", "rules", "tools", "v1", "v2", "v3", "v4", "react"], required=True)
    ap.add_argument("--split", choices=["dev", "dev2", "test", "check", "held"], default="dev")
    ap.add_argument("--kg", default=DEFAULT, help="graph tag (seed, seed2, v3.3-llama8b, team-llama8b, team-tools...)")
    ap.add_argument("--bs", type=int, default=15, help="sentences per request")
    ap.add_argument("--graph-only", action="store_true", help="second agent: do not analyse unknown words on the spot")
    a = ap.parse_args()
    evaluate(a.system, a.split, a.bs, a.kg, not a.graph_only)
