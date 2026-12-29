"""Web interface: lemmatise a sentence, explore the graph, read the traces.   python -m bkg.app  ->  http://localhost:7860"""
import json, os, re
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr
from .corpus import Corpus, norm
from .evaluate import lemmatise, lemmatise_targeted
from .kg import DEFAULT, KG
from .llm import LOG, LLM
from .react import solve_all

kg = KG.load()
freq = Corpus(full=bool(kg.examined)).freq       # the counts that the graph was built with
REACT = f"{LOG}/react_v3.3-llama8b.jsonl"        # recorded runs of the ReAct agent


def tokenise(sentence):
    """Words as in the treebank: d'he -> d' he, and "he devoa" kept as one word when the graph knows it."""
    words = re.findall(r"\b[dnm]['’](?=\w)|\w+(?:['’-]\w+)*", sentence, re.I)
    out = []
    for w in words:
        if out and norm(f"{out[-1]} {w}") in kg.G:
            out[-1] += f" {w}"
        else:
            out.append(w)
    return out


def run(sentence, use_llm):
    forms = tokenise(sentence)
    chunk = [[(f, "") for f in forms]]
    try:                                         # without the LLM: graph + analysis of unknown words; with it: v4
        pred, h = (lemmatise_targeted(chunk, LLM(), kg, freq) if use_llm else lemmatise(chunk, None, kg, freq if kg.examined else None))[0]
    except SystemExit as e:
        raise gr.Error(str(e))
    why = lambda f, p, x: ", ".join(f"{l} ({r})" for l, r in x["kg"]) or ("analysed by the tools or the LLM" if p != norm(f) else "?")
    return [[f, p, why(f, p, x)] for f, p, x in zip(forms, pred, h)]


def explore(lemma):
    return [list(x) for x in kg.forms_of(lemma.strip().lower())]


def decisions():
    """What each role answered for each form: {form: {"options": [...], "proposer": lemma, "verifier": lemma, "judge": lemma}}."""
    out = {}
    for tag in ("v3.2-llama8b", "v3.3-llama8b"):                  # decisions of the first agent, reused as the proposer's
        for d in map(json.loads, open(f"{LOG}/agent_log_{tag}.jsonl", encoding="utf-8")):
            out[d["form"]] = {"options": d["candidates"] or [], "proposer": d["choice"] if d["accepted"] else d["form"]}
    for d in map(json.loads, open(f"{LOG}/team.jsonl", encoding="utf-8")):
        out.setdefault(d["form"], {}).update({"options": d["options"], d["role"]: d["lemma"]})
    return out


DECISIONS = decisions()


def traces(words):
    wanted = [norm(w) for w in re.split(r"[\s,;]+", words) if w] or sorted(DECISIONS, key=lambda w: -freq[w])[:50]
    return [[w, freq[w], ", ".join(d.get("options", [])), d.get("proposer", ""), d.get("verifier", ""), d.get("judge", ""),
             ", ".join(l for l, _ in kg.lookup(w)) or "(no link)"] for w in wanted if (d := DECISIONS.get(w))]


def recorded(word):
    """Last run of the ReAct agent on this word in the logs, if any."""
    runs = map(json.loads, open(REACT, encoding="utf-8")) if os.path.exists(REACT) else []
    return next(((r["lemma"], r["steps"], r["sentence"]) for r in reversed(list(runs)) if norm(r["word"]) == norm(word)), None)


def watch(word, sentence):
    try:
        lemma, steps = solve_all([(word.strip(), sentence or word)])[0]
    except SystemExit as e:                      # no key or no credit: show a recorded run instead
        if not (past := recorded(word.strip())):
            raise gr.Error(str(e))
        lemma, steps, seen_in = past
        gr.Info(f"{e} Showing a recorded run, for the sentence: {seen_in}")
    return lemma, [[n, s.get("thought", ""), s.get("tool", "(answer)"),
                    json.dumps(s.get("args", s.get("lemma", "")), ensure_ascii=False), s.get("observation", "")]
                   for n, s in enumerate(steps, 1)]


with gr.Blocks(title="Breton morphological KG") as demo:
    gr.Markdown(f"# Breton morphological knowledge graph\nGraph `{DEFAULT}`: {kg.stats()}")
    with gr.Tab("Lemmatise"):
        s, u = gr.Textbox(label="Breton sentence", value="Lennet he devoa ur gontadenn d'he bugel"), gr.Checkbox(label="Use the LLM")
        out = gr.Dataframe(headers=["form", "lemma", "why"])
        gr.Button("Run").click(run, [s, u], out)
    with gr.Tab("Watch the agent"):
        w = gr.Textbox(label="Word", value="gontadenn")
        ws = gr.Textbox(label="Sentence", value="Lennet he devoa ur gontadenn d'he bugel")
        wl = gr.Textbox(label="Lemma")
        wt = gr.Dataframe(headers=["step", "thought", "tool", "arguments", "observation"], wrap=True,
                          column_widths=["8%", "30%", "14%", "18%", "30%"])
        gr.Button("Run the agent (without an API key: recorded runs, e.g. gontadenn, gompren, ket)").click(watch, [w, ws], [wl, wt])
    with gr.Tab("Explore the graph"):
        l = gr.Textbox(label="Lemma", value="bezañ")
        o2 = gr.Dataframe(headers=["form", "rule", "origin"])
        gr.Button("Show forms").click(explore, l, o2)
    with gr.Tab("Graph-building decisions"):
        n = gr.Textbox(label="Forms (empty: the 50 most frequent)", value="gein, viz, chomo, zad, poent, prenet")
        o3 = gr.Dataframe(headers=["form", "count", "options", "proposer", "verifier", "judge", "lemma in the graph"])
        gr.Button("Load").click(traces, n, o3)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
