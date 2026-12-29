"""MCP server exposing the Breton knowledge graph and the corpus tools.

    python -m bkg.mcp_server            # stdio (Claude Desktop, MCP Inspector...)
    python -m bkg.mcp_server --http     # streamable HTTP on http://localhost:8000/mcp
"""
import sys
from mcp.server.fastmcp import FastMCP
from .corpus import Corpus, norm
from .kg import KG
from . import agent, evaluate, tools

mcp = FastMCP("breton-kg", host="0.0.0.0", port=8000, log_level="WARNING")
corpus = Corpus()
kg = KG.load()                                  # KG_VERSION picks another graph
freq = Corpus(full=True).freq if kg.examined else corpus.freq      # the counts that the graph was built with


@mcp.tool()
def lookup(form: str, prev: str = "", next: str = "") -> list[dict]:
    """Candidate lemmas of a Breton word form from the knowledge graph. Give the previous and next words for context."""
    return [{"lemma": l, "rule": r} for l, r in kg.lookup(form, prev, next)]


@mcp.tool()
def lemmatise(sentence: list[str]) -> list[dict]:
    """Lemma of each word of a Breton sentence, given as a list of words: graph first, unknown words analysed on the spot."""
    lemmas = evaluate.lemmatise([[(w, "") for w in sentence]], None, kg, freq if kg.examined else None)[0][0]
    return [{"form": w, "lemma": l} for w, l in zip(sentence, lemmas)]


@mcp.tool()
def forms_of(lemma: str) -> list[dict]:
    """All word forms linked to a lemma in the knowledge graph, with the rule and the origin of each link."""
    return [{"form": f, "rule": r, "origin": o} for f, r, o in kg.forms_of(lemma)]


@mcp.tool()
def demutate(form: str) -> list[dict]:
    """Possible radicals of a form with an initial consonant mutation, with their corpus frequency."""
    return [{"radical": r, "mutation": m, "freq": n} for r, m, n in tools.demutate(form, freq)]


@mcp.tool()
def verb_candidates(form: str) -> list[str]:
    """Infinitives that a verb form could inflect, attested in the corpus."""
    return tools.verb_candidates(form, freq)


@mcp.tool()
def plural_candidates(form: str) -> list[str]:
    """Singulars that a plural noun could come from, attested in the corpus."""
    return agent.plural_candidates(norm(form), freq)


@mcp.tool()
def check_lemma(lemma: str) -> dict:
    """Is this lemma attested in the corpus (at least twice)? Gives its frequency."""
    n = freq[norm(lemma)]
    return {"lemma": lemma, "attested": n >= 2, "freq": n}


@mcp.tool()
def corpus_examples(word: str, n: int = 3) -> list[str]:
    """Sentences of the raw Breton corpus that contain the word."""
    return corpus.examples(word, n)


@mcp.tool()
def kg_stats() -> dict:
    """Size of the knowledge graph and number of links by origin (grammar, treebank conventions, agent)."""
    return kg.stats()


if __name__ == "__main__":
    mcp.run(transport="streamable-http" if "--http" in sys.argv else "stdio")
