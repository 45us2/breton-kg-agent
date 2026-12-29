# Breton morphological knowledge graph agent

An agent mines raw Breton text (Wikipedia) and builds a morphological knowledge graph: form → lemma links, each labelled with the rule that explains it and its origin (grammar, treebank conventions or agent). The graph lemmatises Breton alone or with an LLM, and is served as MCP tools. Evaluation: UD_Breton-KEB, whose lemmas the agent never sees.

M2 TAL, Université Paris Cité, *AI Agents* final project (L. Jourdain), Enzo Dos Reis Batista, December 2026.

## Install

Python 3.10 or later.

```bash
pip install -r requirements.txt
cp .env.example .env        # then put your OpenRouter key in .env (not needed for the graph alone)
```

Or with Docker (starts the web interface):

```bash
docker build -t breton-kg .
docker run -p 7860:7860 --env-file .env breton-kg
```

The data is included: UD_Breton-KEB (`data/br_keb-ud-test.conllu`) and 3,000 Breton Wikipedia articles (`data/corpus.txt`), without the paragraphs that contain a UD sentence. If these files are deleted, the next run downloads them again.

## Try it without an API key

```bash
python -m bkg.app                                     # web interface: http://localhost:7860 (the agent tab replays recorded runs)
python -m bkg.evaluate --system rules --split test    # agent graph alone: 82.3%
python -m bkg.analyse                                 # error types, confidence intervals, precision of the links
```

## Run the experiments

One model does every LLM step, agent and lemmatiser: Llama 3.1 8B on OpenRouter by default. GPT-5 is only the zero-shot reference.

| Command | What it does | LLM requests |
| --- | --- | --- |
| `python run.py v4` | Agent graph v3.2 (verb forms, then mutations), evaluated on dev and check | 4 |
| `python run.py v5` | Agent graph v3.3 (v3.2 + plurals), compared with v3.2 on dev, dev2 and check | 18 |
| `python run.py test` | Test set: copy, seed graph, tools without LLM, agent graph, zero-shot, v1, v4 | 42 |
| `python run.py gpt5` | GPT-5 zero-shot on dev and test | 18 |
| `python run.py extra` | Fairer zero-shot references on test: Llama with one sentence per request, with and without the treebank's lemma conventions; GPT-5 with the conventions | 414 |
| `python run.py react` | ReAct agent on the words the graph does not settle (546 words, dev and dev2) | up to 6 per word |
| `python run.py dev 27b`, `python run.py v3 27b` | Earlier versions with Qwen3.8-27B (Groq key needed) | varies |

The agent's decisions are in `logs/` and are replayed, so rebuilding the graphs costs no request. To rebuild them from scratch, move `logs/agent_log_*` away first (about 100 more requests; the result can differ slightly, as the LLM is not deterministic).

**Systems.** `copy`: the form itself. `baseline`: zero-shot LLM. `rules`: graph alone, no LLM (`--kg seed` for the hand-written part only). `tools`: ablation, the agent graph rebuilt with the tools' most frequent candidate instead of the LLM's answer. `v1`: LLM + seed graph. `v4`: the LLM is asked only about the words the agent graph does not settle. `react`: a ReAct agent takes each of these words and chooses its own tools through the MCP server, with a corpus check that can send its answer back. `v2` and `v3` are earlier versions, described in `bkg/evaluate.py`.

**Agent graphs.** `v2`: the LLM chooses among tool candidates. `v2.1`: it may give another infinitive, accepted if the corpus attests it. `v3`, `v3.1`: every verb form seen at least twice, plus a mutation pass (without hard mutation from v3.1). `v3.2`: words left out of an answer are asked again. `v3.3`: plural pass. `logs/agent_log_v2-mixed.jsonl` is an early run made partly with gpt-oss-120b, kept for the record.

**Splits** (the treebank has a single file, named "test"): dev = sentences 0–49, used to design the rules; test = 50–249, run once the method was fixed; check = 250–299, inspected during development; dev2 = 300–399, used to accept v3.3; held = 400–883, never used during development, scored once at the end for the systems without an LLM.

## Results (lemma accuracy on test, 2,699 words)

| System | Accuracy |
| --- | --- |
| Copy of the form | 61.3% |
| Llama 3.1 8B zero-shot, 15 sentences per request | 61.3% |
| Llama 3.1 8B zero-shot, 1 sentence per request | 57.1% |
| Seed graph (hand-written) | 76.4% |
| Same graph built without the LLM (most frequent candidate of the tools) | 80.0% |
| **Agent graph v3.3** | **82.3%** |
| Agent graph + Llama (v4) | 81.9% |
| GPT-5 zero-shot | 87.1% |
| GPT-5 zero-shot, told the treebank's lemma conventions | 93.4% |

On the held split (4,750 words), the seed graph scores 76.4%, the tools without the LLM 80.0% and the agent graph 82.0%.

The seed graph contains the treebank's lemma conventions (*ar* → *an*, *indirect*...), so the last line is the fair comparison with GPT-5.

The ReAct agent was only evaluated on dev and dev2, where it scores lower than the graph alone: 86.9% against 90.0%, and 79.4% against 81.8%.

## MCP server

```bash
python -m bkg.mcp_server            # stdio
python -m bkg.mcp_server --http     # http://localhost:8000/mcp
npx @modelcontextprotocol/inspector python -m bkg.mcp_server     # to try the tools
```

Tools: `lookup(form, prev, next)`, `forms_of(lemma)`, `demutate(form)`, `verb_candidates(form)`, `plural_candidates(form)`, `check_lemma(lemma)`, `corpus_examples(word, n)`, `kg_stats()`. `KG_VERSION=seed` (or another tag) loads another graph here and in the web interface.

## Files

| Path | Content |
| --- | --- |
| `bkg/rules.py` | Seed knowledge: mutations, endings, irregular paradigms, lemma conventions |
| `bkg/corpus.py`, `bkg/tools.py` | Data and splits; corpus tools (demutation, infinitive and singular candidates) |
| `bkg/agent.py` | Agent loop: tool candidates → LLM decision → corpus check → graph |
| `bkg/react.py` | ReAct agent, client of the MCP server. One word: `python -m bkg.react gontadenn "Lennet he devoa ur gontadenn"` |
| `bkg/kg.py` | Knowledge graph and context-aware lookup |
| `bkg/evaluate.py`, `bkg/analyse.py` | Systems and scores; analyses of the report |
| `bkg/llm.py` | LLM client: retries, trace of every call |
| `bkg/mcp_server.py`, `bkg/app.py` | MCP server; web interface |
| `data/kg_<tag>.json` | Graphs |
| `data/corpus.txt`, `data/br_keb-ud-test.conllu` | Raw corpus; gold data |
| `logs/agent_log_<tag>.jsonl`, `logs/react_<tag>.jsonl`, `logs/llm_calls.jsonl` | Graph-building decisions; ReAct traces; every LLM call |
| `results/` | Predictions per sentence, `summary.csv` with one line per run |

## Data

UD_Breton-KEB (Tyers & Ravishankar, 2018), CC BY-SA 4.0: its sentences also appear in `results/` and `logs/`. The mutation rules follow [ARBRES](https://arbres.iker.cnrs.fr/index.php?title=Les_mutations_consonantiques) (CNRS). Breton Wikipedia, dump of 1 November 2023, CC BY-SA.
