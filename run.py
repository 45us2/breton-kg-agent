"""Runs the experiments of the report, on any OS.

    python run.py <stage>

    first      first agent: graph v3.3-llama8b, its ablation without the LLM, and Llama on the words that the graph does not settle
    team       second agent (proposer, verifier, judge): final graph "team-llama8b", its ablation, scores on every split
    baselines  copy, Llama 3.1 8B and GPT-5 zero-shot, with and without the treebank's lemma conventions
    translate  Breton to French with Llama and a dictionary looked up with or without the graph
    analyse    tables of the report: confidence intervals, one role or three, comparison with Apertium
    react      ReAct agent (the LLM chooses its own tools through MCP), on dev and dev2
    all        everything but react

Every answer of the models is in logs/ and is replayed: these stages need no API key and cost nothing. Only react sends new
requests. To run everything again, move logs/ away first and put an OpenRouter key in .env.
"""
import subprocess, sys
import bkg                                                      # loads .env

STAGES = ("first", "team", "baselines", "translate", "analyse")
FIRST = "v3.3-llama8b"


def step(*args):
    print("\n>>>", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-m", *args], check=True)


def ev(system, split, *args):
    step("bkg.evaluate", "--system", system, "--split", split, *args)


def run(stage):
    if stage == "first":
        step("bkg.agent")
        for sp in ("dev", "dev2", "check", "test", "held"):
            ev("rules", sp, "--kg", "seed"); ev("tools", sp, "--kg", FIRST); ev("rules", sp, "--kg", FIRST)
        for sp in ("dev", "dev2", "test"):
            ev("v4", sp, "--kg", FIRST)
    elif stage == "team":
        step("bkg.team")
        for sp in ("dev", "dev2", "check", "test", "held"):
            ev("rules", sp, "--kg", "seed2", "--graph-only")
            for kg in ("seed2", "team-tools", "team-llama8b"):
                ev("rules", sp, "--kg", kg)
    elif stage == "baselines":
        for sp in ("test", "held"):
            ev("copy", sp)
            for system in ("baseline", "baseline-conv"):
                ev(system, sp, "--bs", "1"); ev(system, sp, "--gpt5")
        ev("baseline", "test")                                  # 15 sentences per request
    elif stage == "translate":
        for sp in ("devs", "test", "held"):
            step("bkg.translate", "run", sp)
    elif stage == "analyse":
        step("bkg.analyse"); step("bkg.reference"); step("bkg.translate", "cover")
    elif stage == "react":
        ev("react", "dev", "--kg", FIRST); ev("react", "dev2", "--kg", FIRST)


stage = sys.argv[1] if len(sys.argv) == 2 else ""
if stage not in STAGES + ("react", "all"):
    sys.exit(__doc__)
for s in STAGES if stage == "all" else (stage,):
    run(s)
