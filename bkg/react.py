"""ReAct agent: for each word that the graph does not settle, the LLM chooses its own tools, one call at a time.

Thought -> action -> observation, until the LLM gives a lemma. Tools are discovered and called through the MCP server
(bkg.mcp_server). A lemma that the corpus does not attest is refused and the reason goes back to the LLM, which can try
again. An agent that repeats itself is asked to conclude. Actions are plain JSON, so any chat model works.
Every step is written to logs/react_<graph>.jsonl.

    python -m bkg.react gontadenn "Lennet he devoa ur gontadenn d'he bugel"      # one word, printed step by step
    python -m bkg.evaluate --system react --split dev                            # whole split
"""
import asyncio, json, os, re, sys, time
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from .corpus import norm
from .kg import DEFAULT
from .llm import LOG, LLM

MAX_STEPS, PARALLEL = 6, 8
# The examples use words that do not occur in UD
PROMPT = """Tu es un agent qui cherche le lemme d'un mot breton : l'infinitif pour un verbe, le singulier pour un nom, et toujours la forme sans mutation initiale. Un mot qui n'est ni fléchi ni muté est son propre lemme.

Outils :
{tools}

À chaque tour, réponds par UN SEUL objet JSON, sans autre texte :
- pour appeler un outil : {{"thought": "...", "tool": "nom", "args": {{...}}}}
- pour conclure : {{"thought": "...", "lemma": "..."}}

Choisis toi-même les outils utiles, au plus {steps} tours. N'invente jamais une observation. Dès que tu connais le lemme, conclus.

Exemple 1, mot « vinistr » :
Tour 1 : {{"thought": "v- peut venir de m- ou b-.", "tool": "demutate", "args": {{"form": "vinistr"}}}}
Observation : {{ "radical": "vinistr", "mutation": "aucune", "freq": 3 }} {{ "radical": "ministr", "mutation": "douce", "freq": 149 }}
Tour 2 : {{"thought": "ministr est bien plus fréquent : vinistr est sa forme mutée.", "lemma": "ministr"}}

Exemple 2, mot « kristen » :
Tour 1 : {{"thought": "Ni mutation ni terminaison : c'est déjà le lemme.", "lemma": "kristen"}}

À toi.
Phrase : {sentence}
Mot à lemmatiser : {word}
"""


# Separate request, without the tool list: shown the tools again, a small model keeps calling them
CONCLUDE = """Donne le lemme d'un mot breton : l'infinitif pour un verbe, le singulier pour un nom, et toujours la forme sans mutation initiale. Un mot qui n'est ni fléchi ni muté est son propre lemme.

Phrase : {sentence}
Mot : {word}

Ce que les outils ont trouvé :
{evidence}

Réponds seulement par un objet JSON : {{"thought": "une phrase", "lemma": "..."}}
"""


def first_json(text):
    """The first JSON object only: small models often go on and invent the next observations."""
    i = text.find("{")
    try:
        return json.JSONDecoder().raw_decode(text[i:])[0] if i >= 0 else None
    except ValueError:
        return None


async def call(session, tool, args):
    try:
        r = await session.call_tool(tool, args if isinstance(args, dict) else {})
        return " ".join(" ".join(c.text.split()) for c in r.content if hasattr(c, "text"))[:700] or "aucun résultat"
    except Exception as e:
        return f"erreur : {e}"[:300]


async def solve(session, llm, tools, word, sentence):
    """Returns (lemma, steps). The LLM chooses its tools; the code only stops it from going round in circles:
    first repeated call -> it is told which tools it has not tried; second one, or last turn -> it must conclude."""
    names = re.findall(r"^- (\w+)", tools, re.M)
    prompt = PROMPT.format(tools=tools, steps=MAX_STEPS, sentence=sentence, word=word)
    steps, evidence, hint, repeats = [], {}, "", 0

    async def think(p):
        act = first_json(await asyncio.to_thread(llm.ask, p, 300))
        return act if isinstance(act, dict) else {}

    async def accept(step):
        """The lemma if it is the word itself or attested in the corpus, else None."""
        lemma = norm(step["lemma"].strip())
        return lemma if lemma == norm(word) or json.loads(await call(session, "check_lemma", {"lemma": lemma}))["attested"] else None

    for n in range(MAX_STEPS - 1):
        step = await think(prompt + hint)
        if isinstance(step.get("lemma"), str) and step["lemma"].strip():
            if lemma := await accept(step):
                return lemma, steps + [step]
            obs = f"« {step['lemma']} » refusé : absent du corpus. Propose un autre lemme ou appelle un outil."
        elif step.get("tool"):
            key = f"{step['tool']}({json.dumps(step.get('args'), ensure_ascii=False, sort_keys=True)})"
            if key in evidence:
                repeats += 1
                untried = [t for t in names if not any(k.startswith(t + "(") for k in evidence)]
                steps.append({**step, "observation": "appel déjà fait"})
                if repeats == 2 or not untried:
                    break
                # The repeated turn stays out of the prompt: a small model would imitate it
                hint = f"\n{key} est déjà fait. Conclus avec \"lemma\", ou essaie un autre outil : {', '.join(untried)}.\n"
                continue
            obs = evidence[key] = await call(session, str(step["tool"]), step.get("args"))
        else:
            obs = "réponse illisible : un seul objet JSON avec \"tool\" ou \"lemma\"."
        steps.append({**step, "observation": obs})
        prompt += f"\nTour {n + 1} : {json.dumps(step, ensure_ascii=False)}\nObservation : {obs}\n"
        hint = ""
    found = "\n".join(f"- {k} : {v}" for k, v in evidence.items()) or "- rien"
    step = await think(CONCLUDE.format(sentence=sentence, word=word, evidence=found))
    lemma = await accept(step) if isinstance(step.get("lemma"), str) and step["lemma"].strip() else None
    return lemma or norm(word), steps + [{**step, "forced": True}]


async def _solve_all(jobs, llm, kg_version):
    server = StdioServerParameters(command=sys.executable, args=["-m", "bkg.mcp_server"],
                                   env={**os.environ, "KG_VERSION": kg_version, "PYTHONIOENCODING": "utf-8"})
    async with stdio_client(server) as (r, w), ClientSession(r, w) as session:
        await session.initialize()
        tools = "\n".join(f"- {t.name}({', '.join(t.inputSchema.get('properties', {}))}) : {t.description}"
                          for t in (await session.list_tools()).tools if t.name not in ("kg_stats", "lemmatise"))      # its job is what "lemmatise" does
        gate, done = asyncio.Semaphore(PARALLEL), []

        async def one(word, sentence):
            async with gate:
                lemma, steps = await solve(session, llm, tools, word, sentence)
            with open(f"{LOG}/react_{kg_version}.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": llm.model, "word": word,
                                    "sentence": sentence, "lemma": lemma, "steps": steps}, ensure_ascii=False) + "\n")
            done.append(word)
            if len(done) % 25 == 0:
                print(f"react: {len(done)}/{len(jobs)} words", flush=True)
            return lemma, steps

        return await asyncio.gather(*(one(*j) for j in jobs))


def solve_all(jobs, llm=None, kg_version=DEFAULT):
    """jobs: [(word, sentence)]. Returns [(lemma, steps)]."""
    return asyncio.run(_solve_all(jobs, llm or LLM(), kg_version)) if jobs else []


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    lemma, steps = solve_all([(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else sys.argv[1])])[0]
    for n, s in enumerate(steps, 1):
        print(f"{n}. {s.get('thought', '')}\n   {s.get('tool', 'lemma')} {json.dumps(s.get('args', s.get('lemma', '')), ensure_ascii=False)}"
              + (f"\n   -> {s['observation']}" if "observation" in s else ""))
    print("Lemma:", lemma)
