"""ReAct agent: for each word that the graph does not settle, the LLM chooses its own tools, one call at a time.

Thought -> action -> observation, until the LLM gives a lemma. Tools are discovered and called through the MCP server
(bkg.mcp_server) and given to the LLM with the native tool calling of its server; giving the lemma is one more tool. A lemma
that the corpus does not attest is refused and the reason goes back to the LLM, which can try again. An agent that repeats
itself must conclude. Every step is written to logs/react_native_<graph>.jsonl.

    python -m bkg.react gontadenn "Lennet he devoa ur gontadenn d'he bugel"      # one word, printed step by step
    python -m bkg.evaluate --system react --split dev --kg v3.3-llama8b         # whole split
"""
import asyncio, copy, json, os, sys, time
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from .corpus import norm
from .kg import DEFAULT
from .llm import LOG, LLM

MAX_STEPS, PARALLEL = 6, 8
# The examples use words that do not occur in UD
PROMPT = """Tu es un agent qui cherche le lemme d'un mot breton : l'infinitif pour un verbe, le singulier pour un nom, et toujours la forme sans mutation initiale. Un mot qui n'est ni fléchi ni muté est son propre lemme.

À chaque tour, appelle un seul outil. Choisis toi-même les outils utiles, au plus {steps} tours. Dès que tu connais le lemme, donne-le avec give_lemma.

Exemple 1, mot « vinistr » : v- peut venir de m- ou b-, donc demutate(form="vinistr"). Le résultat contient ministr, bien plus fréquent : vinistr est sa forme mutée, donc give_lemma(lemma="ministr").
Exemple 2, mot « kristen » : ni mutation ni terminaison, c'est déjà le lemme, donc give_lemma(lemma="kristen")."""
QUESTION = "Phrase : {sentence}\nMot à lemmatiser : {word}"


def function(name, description, schema):
    """A tool in the format of the OpenAI API, with a "thought" to fill in before the other arguments."""
    schema = copy.deepcopy(schema)
    schema["properties"] = {"thought": {"type": "string", "description": "Why this call, in one short sentence"},
                            **schema.get("properties", {})}
    schema["required"] = ["thought", *schema.get("required", [])]
    return {"type": "function", "function": {"name": name, "description": description, "parameters": schema}}


GIVE_LEMMA = function("give_lemma", "Give the lemma of the word and stop.",
                      {"type": "object", "properties": {"lemma": {"type": "string"}}, "required": ["lemma"]})


async def call(session, tool, args):
    try:
        r = await session.call_tool(tool, args)
        return " ".join(" ".join(c.text.split()) for c in r.content if hasattr(c, "text"))[:700] or "aucun résultat"
    except Exception as e:
        return f"erreur : {e}"[:300]


async def solve(session, llm, tools, word, sentence):
    """Returns (lemma, steps). The LLM chooses its tools; the code only stops it from going round in circles:
    first repeated call -> it is told which tools it has not tried; second one, or last turn -> it must conclude."""
    messages = [{"role": "system", "content": PROMPT.format(steps=MAX_STEPS)},
                {"role": "user", "content": QUESTION.format(sentence=sentence, word=word)}]
    names = [t["function"]["name"] for t in tools if t is not GIVE_LEMMA]
    steps, seen, repeats = [], set(), 0

    for n in range(1, MAX_STEPS + 1):
        forced = n == MAX_STEPS or repeats == 2
        answer = await asyncio.to_thread(llm.call_tool, messages, tools, "give_lemma" if forced else None)
        tool, args = answer.get("tool"), dict(answer.get("args", {}))
        thought, lemma = str(args.pop("thought", "")), args.get("lemma")
        if tool == "give_lemma" and isinstance(lemma, str) and lemma.strip():
            lemma = norm(lemma.strip())
            step = {"thought": thought, "lemma": lemma, **({"forced": True} if forced else {})}
            if lemma == norm(word) or json.loads(await call(session, "check_lemma", {"lemma": lemma}))["attested"]:
                return lemma, steps + [step]
            obs = f"« {lemma} » refusé : absent du corpus. Propose un autre lemme ou appelle un outil."
        elif tool in names:
            step, key = {"thought": thought, "tool": tool, "args": args}, (tool, json.dumps(args, sort_keys=True))
            if key in seen:
                repeats += 1
                untried = ", ".join(t for t in names if t not in {k[0] for k in seen})
                obs = "appel déjà fait. Conclus avec give_lemma" + (f", ou essaie un autre outil : {untried}." if untried else ".")
            else:
                seen.add(key)
                obs = await call(session, tool, args)
        else:
            step = {"thought": thought or answer.get("text", ""), "tool": tool or "(no call)", "args": args}
            obs = "appel illisible : appelle un des outils."
        steps.append({**step, "observation": obs})
        if forced:
            break
        if tool:
            messages += [{"role": "assistant", "content": None, "tool_calls": [{"id": f"call_{n}", "type": "function", "function":
                          {"name": tool, "arguments": json.dumps(answer["args"], ensure_ascii=False)}}]},
                         {"role": "tool", "tool_call_id": f"call_{n}", "content": obs}]
        else:
            messages += [{"role": "user", "content": obs}]
    return norm(word), steps


def recorded(kg_version=DEFAULT):
    """Runs in the log: {(word, sentence): run}."""
    path = f"{LOG}/react_native_{kg_version}.jsonl"
    runs = map(json.loads, open(path, encoding="utf-8")) if os.path.exists(path) else []
    return {(r["word"], r["sentence"]): r for r in runs}


async def _solve_all(jobs, llm, kg_version):
    server = StdioServerParameters(command=sys.executable, args=["-m", "bkg.mcp_server"],
                                   env={**os.environ, "KG_VERSION": kg_version, "PYTHONIOENCODING": "utf-8"})
    async with stdio_client(server) as (r, w), ClientSession(r, w) as session:
        await session.initialize()
        tools = [function(t.name, t.description, t.inputSchema) for t in (await session.list_tools()).tools
                 if t.name not in ("kg_stats", "lemmatise")] + [GIVE_LEMMA]              # "lemmatise" would do the job
        gate, done, known = asyncio.Semaphore(PARALLEL), [], recorded(kg_version)

        async def one(word, sentence):
            async with gate:
                lemma, steps = await solve(session, llm, tools, word, sentence)
            if known.get((word, sentence), {}).get("steps") != steps:                    # not a replay
                with open(f"{LOG}/react_native_{kg_version}.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": llm.model, "word": word,
                                        "sentence": sentence, "lemma": lemma, "steps": steps}, ensure_ascii=False) + "\n")
            done.append(word)
            if len(done) % 25 == 0:
                print(f"react: {len(done)}/{len(jobs)} words", flush=True)
            return lemma, steps

        return await asyncio.gather(*(one(*j) for j in jobs))


def solve_all(jobs, llm=None, kg_version=DEFAULT):
    """jobs: [(word, sentence)]. Returns [(lemma, steps)]. A request already in the logs is replayed."""
    return asyncio.run(_solve_all(jobs, llm or LLM(replay=True), kg_version)) if jobs else []


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    lemma, steps = solve_all([(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else sys.argv[1])])[0]
    for n, s in enumerate(steps, 1):
        print(f"{n}. {s.get('thought', '')}\n   {s.get('tool', 'lemma')} {json.dumps(s.get('args', s.get('lemma', '')), ensure_ascii=False)}"
              + (f"\n   -> {s['observation']}" if "observation" in s else ""))
    print("Lemma:", lemma)
