"""Web interface: lemmatise a sentence, explore the graph, read the traces.   python -m bkg.app  ->  http://localhost:7860"""
import json, os, re
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr
from .corpus import Corpus, norm
from .evaluate import lemmatise, lemmatise_targeted
from .kg import DEFAULT, KG
from .llm import LOG, LLM
from .react import solve_all

corpus, kg = Corpus(), KG.load()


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
    try:                                         # without the LLM: graph alone; with it: v4
        pred, h = (lemmatise_targeted(chunk, LLM(), kg, corpus.freq) if use_llm else lemmatise(chunk, None, kg))[0]
    except SystemExit as e:
        raise gr.Error(str(e))
    return [[f, p, ", ".join(f"{l} ({r})" for l, r in x["kg"] + x["tools"]) or "?"] for f, p, x in zip(forms, pred, h)]


def explore(lemma):
    return [list(x) for x in kg.forms_of(lemma.strip().lower())]


def traces(n):
    path = f"{LOG}/agent_log_{DEFAULT}.jsonl"
    lines = open(path, encoding="utf-8").read().splitlines()[-int(n):] if os.path.exists(path) else []
    return [[d["form"], ", ".join(d["candidates"] or []), d["choice"], d["accepted"]] for d in map(json.loads, lines)]


def recorded(word):
    """Last run of the ReAct agent on this word in the logs, if any."""
    path = f"{LOG}/react_{DEFAULT}.jsonl"
    runs = map(json.loads, open(path, encoding="utf-8")) if os.path.exists(path) else []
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
        out = gr.Dataframe(headers=["form", "lemma", "hints"])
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
        n = gr.Number(label="Last decisions", value=50)
        o3 = gr.Dataframe(headers=["form", "candidates", "choice", "accepted"])
        gr.Button("Load").click(traces, n, o3)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
