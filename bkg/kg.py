"""Morphological knowledge graph: form and lemma nodes, form -> lemma edges labelled with a rule and an origin
(who added the link: grammar, KEB conventions or the agent)."""
import collections, functools, json, os
import networkx as nx
from .corpus import DATA, norm
from .rules import CONV, MORE_CONV, MUT, NOT_VERBS, PARADIGMS, PERS_SUF, PLURALS, PREP, TABLES

DEFAULT = os.environ.get("KG_VERSION", "team-llama8b")          # final graph of the report
# Graphs saved before 29 Dec, 22:30 lost the origin of their links: it is recovered from the rule
ORIGIN = {"paradigme irrégulier": "grammaire", "convention UD": "conventions KEB"}


class KG:
    def __init__(self, G=None):
        self.G = G if G is not None else nx.MultiDiGraph()

    @classmethod
    def seed(cls, full=False):
        """Hand-written knowledge. full=True adds the full verb tables, irregular plurals and conventions of the second agent."""
        kg = cls()
        for lemma, forms in PARADIGMS.items():
            for f in forms.split(","):
                kg.add(norm(f.strip()), lemma, "paradigme irrégulier", "grammaire")
        for f, l in CONV.items():
            kg.add(f, l, "convention UD", "conventions KEB")
        if full:
            for lemma, (radical, mutated, forms) in TABLES.items():
                for f in forms.split():
                    for m in [radical] + mutated.replace("-", " ").split(" ") * bool(radical):
                        if (g := m + f[len(radical):]) not in kg.G and g not in NOT_VERBS:
                            kg.add(g, lemma, "paradigme irrégulier", "grammaire")
            for f, l in PLURALS.items():
                for m in [f] + [m + f[len(r):] for m, r, _ in MUT if f.startswith(r) and m + f[len(r):] not in kg.G]:
                    kg.add(m, l, "pluriel irrégulier", "grammaire")
            for f, l in MORE_CONV.items():
                if f not in kg.G:
                    kg.add(f, l, "convention UD", "conventions KEB")
        return kg

    @classmethod
    def load(cls, version=DEFAULT):
        """version: "seed" or "seed2" (hand-written part of the first and second agent) or the tag of a saved agent graph.
        A wrong tag is an error."""
        if version in ("seed", "seed2"):
            return cls.seed(full=version == "seed2")
        with open(f"{DATA}/kg_{version}.json", encoding="utf-8") as f:
            G = nx.node_link_graph(json.load(f), edges="edges")
        for *_, d in G.edges(data=True):
            d.setdefault("origin", ORIGIN.get(d["rule"], "agent"))
        return cls(G)

    def save(self, version):
        os.makedirs(DATA, exist_ok=True)
        with open(f"{DATA}/kg_{version}.json", "w", encoding="utf-8") as f:
            json.dump(nx.node_link_data(self.G, edges="edges"), f, ensure_ascii=False)

    def add(self, form, lemma, rule, origin):
        self.G.add_node(lemma, type="lemma")
        self.G.add_node(form, type="form")
        self.G.add_edge(form, lemma, rule=rule, origin=origin)   # not "source": node-link JSON overwrites that key

    @functools.cached_property
    def examined(self):
        """Forms that the second agent has already judged, linked or not."""
        return set(self.G.graph.get("examined", ()))

    def lookup(self, form, prev="", nxt=""):
        """Candidate lemmas for a form, using the previous and next word as context."""
        f, p, n = norm(form), norm(prev), norm(nxt)
        if f in PERS_SUF and p in PREP:
            return [("indirect", "suffixe de préposition conjuguée")]
        if f == "bet":
            kaout = {u for u, v in self.G.in_edges("kaout")} if "kaout" in self.G else set()
            return [("kaout", "participe, auxiliaire kaout")] if n in kaout else [("bezañ", "participe de bezañ")]
        return sorted({(l, d["rule"]) for _, l, d in self.G.out_edges(f, data=True)}) if f in self.G else []

    def forms_of(self, lemma):
        return sorted({(u, d["rule"], d["origin"]) for u, _, d in self.G.in_edges(lemma, data=True)}) if lemma in self.G else []

    def stats(self):
        return {"nodes": self.G.number_of_nodes(), "edges": self.G.number_of_edges(),
                "edges_by_origin": dict(collections.Counter(d["origin"] for *_, d in self.G.edges(data=True)))}
