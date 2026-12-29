"""Whole pipeline, any OS. One model does every LLM step (agent and lemmatiser); GPT-5 is only the zero-shot reference.

    python run.py <stage> [model]     model: 8b (Llama 3.1 8B on OpenRouter, default) or 27b (Qwen3.8-27B on Groq)

    v4     agent graph v3.2 (verb forms, then mutations), then graph alone and v4 on dev, graph alone on check
    v5     agent graph v3.3 (v3.2 + plurals), compared with v3.2 on dev, dev2 and check
    test   test set, first agent: copy, seed graph, tools without LLM, agent graph v3.3, LLM zero-shot, v1, v4
    gpt5   GPT-5 zero-shot on dev and test (OpenRouter)
    extra  fairer zero-shot references on test: Llama with 1 sentence per request, with and without the treebank's
           lemma conventions, and GPT-5 with the conventions
    react  ReAct agent (the LLM chooses its own tools through MCP) on the words the graph does not settle, on dev and dev2
    team   second agent (proposer, verifier, judge) on the whole Breton Wikipedia: builds graph "team-llama8b" and its
           ablation without the LLM, then scores them on every split. Replayed from logs/team.jsonl: needs no API key
    dev, v3   earlier agent versions (v2, v2.1, v3.1), kept for the iteration log

Agent decisions already in logs/ are replayed, so rebuilding a graph whose log is present costs no request.
Files carry the model: graphs and agent logs a suffix ("-llama8b"; none for 27b), results "@<model>".
"""
import os, subprocess, sys
import bkg                                                      # loads .env

STAGES = ("dev", "v3", "v4", "v5", "test", "gpt5", "extra", "react", "team")
stage = sys.argv[1] if len(sys.argv) > 1 else ""
size = sys.argv[2].lower() if len(sys.argv) > 2 else "8b"
OPENROUTER = dict(LLM_BASE_URL="https://openrouter.ai/api/v1", LLM_API_KEY=os.environ.get("OPENROUTER_API_KEY", ""))
MODELS = {"8b": (dict(OPENROUTER, LLM_MODEL="meta-llama/llama-3.1-8b-instruct"), "-llama8b"),
          "27b": (dict(LLM_BASE_URL="https://api.groq.com/openai/v1", LLM_API_KEY=os.environ.get("LLM_API_KEY", ""),
                       LLM_MODEL="qwen/qwen3.8-27b"), "")}
GPT5 = dict(OPENROUTER, LLM_MODEL="openai/gpt-5")               # default reasoning effort (medium)
if stage not in STAGES or size not in MODELS:
    sys.exit(__doc__)
env, S = MODELS[size]
if stage != "team" and not env["LLM_API_KEY"] or stage in ("gpt5", "extra") and not GPT5["LLM_API_KEY"]:
    sys.exit("Missing API key in .env: OPENROUTER_API_KEY (8b, gpt5) or LLM_API_KEY (27b, Groq).")


def step(args, env=env):
    print("\n>>>", env["LLM_MODEL"], "|", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-m", *args], check=True, env={**os.environ, **env})


def agent(version, n=3000, base=None):
    step(["bkg.agent", "--n", str(n), "--version", version, "--tag", version + S] + (["--base", base + S] if base else []))


def ev(system, split, kg=None, env=env, bs=15, extra=()):
    step(["bkg.evaluate", "--system", system, "--split", split, "--bs", str(bs), *extra] + (["--kg", kg] if kg else []), env)


if stage == "dev":
    for v in ["v2", "v2.1"]:
        agent(v, 400)
        ev("rules", "dev", v + S); ev("rules", "check", v + S); ev("v2", "dev", v + S)
    ev("v1", "dev"); ev("baseline", "dev")
elif stage == "v3":
    agent("v3.1")
    ev("rules", "dev", "v3.1" + S); ev("rules", "check", "v3.1" + S)
    ev("baseline", "dev"); ev("v1", "dev"); ev("v3", "dev", "v3.1" + S)
elif stage == "v4":
    agent("v3.2")
    ev("rules", "dev", "v3.2" + S); ev("rules", "check", "v3.2" + S); ev("v4", "dev", "v3.2" + S)
elif stage == "v5":
    agent("v3.3", base="v3.2")
    for k in ["v3.2" + S, "v3.3" + S]:
        for sp in ["dev", "dev2", "check"]:
            ev("rules", sp, k)
        ev("v4", "dev2", k)
    ev("v4", "dev", "v3.3" + S)
elif stage == "test":
    kg = "v3.3" + S
    ev("copy", "test"); ev("rules", "test", "seed"); ev("tools", "test", kg); ev("rules", "test", kg)
    ev("baseline", "test"); ev("v1", "test"); ev("v4", "test", kg)
elif stage == "gpt5":
    ev("baseline", "dev", env=GPT5); ev("baseline", "test", env=GPT5)
elif stage == "extra":
    ev("copy", "test")
    ev("baseline", "test", bs=1); ev("baseline-conv", "test", bs=1)
    ev("baseline-conv", "test", env=GPT5)
elif stage == "team":
    step(["bkg.team"])
    for sp in ["dev", "dev2", "check", "test", "held"]:
        for k in ["seed2", "team-tools", "team-llama8b"]:
            ev("rules", sp, k)
        ev("rules", sp, "seed2", extra=["--graph-only"]); ev("rules", sp, "team-llama8b", extra=["--graph-only"])
elif stage == "react":
    ev("react", "dev", "v3.3" + S); ev("react", "dev2", "v3.3" + S)
print(open("results/summary.csv", encoding="utf-8").read())
