"""Lemmatisation systems and evaluation on UD_Breton-KEB splits.

    python -m bkg.evaluate --system rules --split held               # final graph, no API key
    python -m bkg.evaluate --system rules --split test --kg seed     # predefined rules only
    python -m bkg.evaluate --system baseline --split test --bs 1

Systems:
  copy           the form itself, lower-cased (what a system has to beat)
  baseline       zero-shot LLM
  baseline-conv  zero-shot LLM told the treebank's lemma conventions, as the seed graph is
  rules          a graph alone, no LLM
  tools          first agent rebuilt without the LLM (most frequent candidate of the tools)
  v4             first graph, then the LLM on the words that it does not settle, by number; the answer is checked against the
                 corpus and the form's stem
  react          first graph, then a ReAct agent on these words: the LLM chooses its own tools through MCP (bkg/react.py)
A request already answered in logs/llm_calls.jsonl is not sent again. A sentence whose answer has the wrong length falls back to
the forms themselves; their number is printed.
"""
import argparse, csv, json, os, time
from concurrent.futures import ThreadPoolExecutor
from .agent import without_llm
from .corpus import Corpus, norm, split
from .kg import DEFAULT, KG
from .llm import GPT5, LLAMA, LLM, parse_json
from .tools import related

FALLBACK = []                                            # sentences whose answer could not be aligned
CONV_TXT = ("Conventions de ce corpus : articles ar, al, an, 'r → an ; ur, ul, un → un ; n' → ne ; d' → da ; pronom personnel "
            "sujet (me, te, eñ, ni, c'hwi) → prpers ; les prépositions conjuguées sont coupées en deux mots, la préposition "
            "(d, de, dezh → da) et sa terminaison personnelle (in, it, añ, i, omp, oc'h, o) → indirect. ")


def hints(forms, kg):
    """The lemmas of each word in the graph, using the previous and next words."""
    pad = ["", *forms, ""]
    return [{"kg": kg.lookup(f, pad[i], pad[i + 2])} for i, f in enumerate(forms)]


def rules_pred(forms, h):
    """The lemma of the graph if it is unique, else the form."""
    return [x["kg"][0][0] if len({l for l, _ in x["kg"]}) == 1 else norm(f) for f, x in zip(forms, h)]


def lemmatise(forms, kg, freq=None):
    """Lemmas of a sentence with a graph alone. freq: second agent, a form that the graph leaves as it is and that the agent never
    examined is analysed on the spot. Returns (lemmas, hints)."""
    from .team import analyse
    h = hints(forms, kg)
    pred = rules_pred(forms, h)
    return ([analyse(norm(f), kg, freq) if freq and p == norm(f) else p for f, p in zip(forms, pred)]), h


def zero_shot(chunk, llm, conv=False):
    """Lemmatises a batch of sentences in one LLM call."""
    blocks = [f"Phrase {j} ({len(s)} mots) :\n{json.dumps([f for f, _ in s], ensure_ascii=False)}" for j, s in enumerate(chunk, 1)]
    res = parse_json(llm.ask("Lemmatise ces phrases bretonnes selon les conventions Universal Dependencies. "
                             + (CONV_TXT if conv else "") + "Réponds uniquement par un objet JSON "
                             '{"1": [lemmes de la phrase 1, même ordre, même longueur], "2": [...], ...}.\n\n' + "\n\n".join(blocks)))
    out = []
    for j, s in enumerate(chunk, 1):
        pred = res.get(str(j), [])
        if not isinstance(pred, list) or len(pred) != len(s):
            FALLBACK.append(j)
            pred = [norm(f) for f, _ in s]               # misaligned answer
        out.append((pred, None))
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


def evaluate(system, split_name, bs=15, kg_version=DEFAULT, unknown=True, model=LLAMA):
    part, zero = split(split_name), system in ("baseline", "baseline-conv")
    llm = None if system in ("copy", "rules", "tools") else LLM(model, replay=True)
    no_kg = system == "copy" or zero
    kg = None if no_kg else without_llm(Corpus().freq) if system == "tools" else KG.load(kg_version)
    second = kg_version.startswith(("team", "seed2"))    # graphs of the second agent: unknown words are analysed on the spot
    spot = system == "rules" and unknown and second
    freq = Corpus(full=spot).freq if spot or system == "v4" else None
    label = "react-native" if system == "react" else system       # the first version, "react", wrote its calls as text
    name = system if no_kg else f"{label}-{kg_version}" + "-graphonly" * (second and not spot)
    name += (f"@{llm.model.split('/')[-1]}" if llm else "") + (f"-bs{bs}" if llm and bs != 15 else "")      # 15 sentences by default
    react = lemmatise_react(part, llm, kg, kg_version) if system == "react" else None

    def work(k):
        chunk = part[k:k + bs]
        return (react[k:k + bs] if react else lemmatise_targeted(chunk, llm, kg, freq) if system == "v4" else
                zero_shot(chunk, llm, system == "baseline-conv") if zero else
                [([norm(f) for f, _ in s], None) if system == "copy" else lemmatise([f for f, _ in s], kg, freq) for s in chunk])

    ok = total = 0
    logs = []
    # GPT-5: one request at a time, as OpenRouter reserves the maximum price of every request in flight
    pool = ThreadPoolExecutor(8 if zero and model != GPT5 else 1)                                           # results stay in order
    starts = range(0, len(part), bs)
    for k, out in zip(starts, pool.map(work, starts)):
        for s, (pred, h) in zip(part[k:k + bs], out):
            gold = [g for _, g in s]
            ok += sum(norm(p) == norm(g) for g, p in zip(gold, pred))
            total += len(s)
            logs.append({"forms": [f for f, _ in s], "gold": gold, "pred": pred, "hints": h})
        if llm and ((k + bs) % 90 == 0 or k + bs >= len(part)):
            print(f"{system}/{split_name}: {min(k + bs, len(part))}/{len(part)} sentences — {ok / total:.1%}", flush=True)
    os.makedirs("results", exist_ok=True)
    with open(f"results/{split_name}_{name}.json", "w", encoding="utf-8") as f:
        json.dump(logs, f, ensure_ascii=False)
    new = not os.path.exists("results/summary.csv")
    with open("results/summary.csv", "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "system", "split", "model", "accuracy", "correct", "words"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M"), name, split_name, llm.model if llm else "-", round(ok / total, 4), ok, total])
    print(f"{name}/{split_name}: {ok / total:.1%} ({ok}/{total})"
          + (f", {len(FALLBACK)} misaligned sentences replaced by their forms" if FALLBACK else ""), flush=True)
    return ok / total


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["copy", "baseline", "baseline-conv", "rules", "tools", "v4", "react"], required=True)
    ap.add_argument("--split", choices=["dev", "dev2", "test", "check", "held"], default="dev")
    ap.add_argument("--kg", default=DEFAULT, help="graph tag: seed, seed2, v3.3-llama8b, team-llama8b, team-tools")
    ap.add_argument("--bs", type=int, default=15, help="sentences per request")
    ap.add_argument("--graph-only", action="store_true", help="second agent: do not analyse unknown words on the spot")
    ap.add_argument("--gpt5", action="store_true", help="GPT-5 instead of Llama 3.1 8B (baselines only)")
    a = ap.parse_args()
    evaluate(a.system, a.split, a.bs, a.kg, not a.graph_only, GPT5 if a.gpt5 else LLAMA)
