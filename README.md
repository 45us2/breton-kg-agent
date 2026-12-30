# What does a small language model add? A morphological knowledge graph of Breton

An agent running on Llama 3.1 8B reads Breton Wikipedia and helps to build a morphological knowledge graph: form → lemma links, each with the rule that explains it and its origin (grammar, treebank conventions or agent). The graph lemmatises Breton without calling the model again. Every graph is also built without the model, to measure what the model adds.

The [article](docs/article.pdf) gives the main results, and the [report](docs/report.pdf) the successive versions and the choices made.

M2 TAL, Université Paris Cité, *AI Agents* final project (L. Jourdain), Enzo Dos Reis Batista, December 2026.

## Install and run

Python 3.10 or later.

```bash
pip install -r requirements.txt
python -m bkg.app             # web interface: http://localhost:7860
python run.py all             # replays every experiment, in about two minutes
```

No API key is needed: every answer of the models is in `logs/` and is replayed. Only the two dictionaries of Apertium are downloaded, the first time. To send new requests, copy `.env.example` to `.env` and put an OpenRouter key in it, or the address of another OpenAI-compatible server (vLLM, Ollama...).

With Docker (web interface):

```bash
docker build -t breton-kg .
docker run -p 7860:7860 breton-kg
```

## Results (lemma accuracy on UD_Breton-KEB)

| System | test (2,699 words) | held (4,750 words) |
| --- | --- | --- |
| Copy of the form | 61.3% | 59.1% |
| Llama 3.1 8B zero-shot | 57.1% | 51.7% |
| Llama 3.1 8B zero-shot + conventions | 44.4% | 45.0% |
| GPT-5 zero-shot | 87.1% | 87.8% |
| GPT-5 zero-shot + conventions | 93.4% | 93.0% |
| Apertium, a dictionary written by experts | 90.7% | 91.1% |
| First agent, without the LLM | 80.0% | 80.0% |
| First agent | 82.3% | 82.0% |
| Second agent, without the LLM | 85.7% | 87.1% |
| Second agent with the proposer alone | 86.7% | 87.3% |
| **Second agent (final graph)** | **86.6%** | **87.3%** |

The graph is much better than the model that helped to build it, but most of its value comes from the rules, the predefined seed and the corpus. The model adds two points when the tools are limited, and nothing significant to the final graph.

## How the final graph is built (`bkg/team.py`)

The tools propose lemmas for the 29,631 forms seen at least three times in the corpus. Then Llama plays three roles:

1. the **proposer** gives a lemma, with the candidates of the tools as hints;
2. the **verifier** does not see that answer and picks one candidate, with a sentence of the corpus as context;
3. if they agree, their answer is kept. If not, the most frequent candidate is taken, except for the 13,031 *risky* forms, for which only loose rules find a candidate: there, the **judge** chooses between the two answers.

A lemma must be one of the candidates, or be attested in the corpus and share the beginning of the form. Chains are followed to the end (*zad* → *dad* → *tad*). When it lemmatises, a word that the agent never examined is analysed with the same tools, without the LLM.

## Experiments

| Command | What it does |
| --- | --- |
| `python run.py first` | First agent (one role): graph, version without the LLM, Llama on the words that the graph does not settle |
| `python run.py team` | Second agent: final graph, version without the LLM, scores on every split |
| `python run.py baselines` | Llama and GPT-5 zero-shot, with and without the conventions of the treebank |
| `python run.py translate` | Breton to French with a dictionary, looked up with or without the graph |
| `python run.py analyse` | Confidence intervals, one role or three, coverage, comparison with Apertium |
| `python run.py react` | ReAct agent, which chooses its own tools through MCP, with native tool calling |
| `python -m bkg.react gontadenn "Lennet he devoa ur gontadenn d'he bugel"` | The ReAct agent on one word, step by step. A new word needs an API key |
| `python -m unittest discover tests` | Tests |

Splits (the treebank has a single file): dev = sentences 0–49, test = 50–249, check = 250–299, dev2 = 300–399, held = 400–883. The agents were designed on dev, check and dev2, then scored once on test and held.

## MCP server

```bash
python -m bkg.mcp_server            # stdio
python -m bkg.mcp_server --http     # http://localhost:8000/mcp
```

Tools: `lemmatise`, `lookup`, `forms_of`, `demutate`, `verb_candidates`, `plural_candidates`, `check_lemma`, `corpus_examples`, `kg_stats`.

## Files

| Path | Content |
| --- | --- |
| `bkg/rules.py`, `bkg/tools.py`, `bkg/corpus.py` | Predefined rules and tables; tools; data and splits |
| `bkg/agent.py`, `bkg/team.py`, `bkg/react.py` | First agent; second agent; ReAct agent |
| `bkg/kg.py` | Knowledge graph |
| `bkg/evaluate.py`, `bkg/analyse.py`, `bkg/reference.py`, `bkg/translate.py` | Systems and scores; analyses; comparison with Apertium; translation |
| `bkg/llm.py` | LLM client: every call is logged and can be replayed |
| `bkg/app.py`, `bkg/mcp_server.py` | Web interface; MCP server |
| `docs/` | Article and report |
| `data/` | Gold data, corpus (3,000 articles), word counts of the full corpus, graphs |
| `logs/` | Every LLM call, every decision of the agents, every step of the ReAct agent |
| `results/` | Predictions for each sentence, and `summary.csv` with one line per run |

`logs/` and `results/` also keep the runs of the earlier versions of the first agent (v2 to v3.2) and of the first ReAct agent, which wrote its calls as text. Their code is in the history of the repository (commits 3985e5f and 8b38c4d).

## Sources

UD_Breton-KEB (Tyers and Ravishankar, 2018), CC BY-SA 4.0. Breton Wikipedia, dump of 1 November 2023, CC BY-SA. The mutation rules follow [ARBRES](https://arbres.iker.cnrs.fr/index.php?title=Les_mutations_consonantiques) (CNRS), and the verb tables come from [Displeger](https://displeger.bzh) and [Wikipedia](https://en.wikipedia.org/wiki/Breton_grammar). The dictionaries of Apertium ([apertium-bre](https://github.com/apertium/apertium-bre), [apertium-br-fr](https://github.com/apertium/apertium-br-fr), GPL) are used for evaluation and translation only, and downloaded when needed.
