"""python -m unittest discover tests      no API key and no request needed"""
import collections, tempfile, unittest
from unittest import mock
from bkg import react, team
from bkg.corpus import SPLITS, load_ud, norm
from bkg.kg import KG
from bkg.tools import demutate, related, strip_suffix, verb_candidates
from bkg.translate import entries

FREQ = collections.Counter({"tad": 90, "zad": 40, "tadoù": 9, "gwelet": 80, "gwelout": 30, "gwelan": 5, "lizher": 9})


class Tools(unittest.TestCase):
    def test_mutations(self):
        found = {r for r, _, _ in demutate("zad", FREQ)}
        self.assertTrue({"zad", "tad", "dad"} <= found)

    def test_plural(self):
        self.assertIn(("tad", 90), [(b, n) for b, _, n in strip_suffix("tadoù", FREQ)])

    def test_infinitives_are_attested(self):
        self.assertEqual(verb_candidates("gwelan", FREQ), ["gwelout"])          # not gwelañ, which the corpus never shows

    def test_answer_for_another_word_is_refused(self):
        self.assertFalse(related("ket", "eur", FREQ))
        self.assertTrue(related("zad", "tad", FREQ))

    def test_apostrophes(self):
        self.assertEqual(norm("C’hoar"), "c'hoar")


class Graph(unittest.TestCase):
    def test_seed(self):
        self.assertEqual({l for l, _ in KG.seed().lookup("eo")}, {"bezañ"})

    def test_conjugated_preposition(self):
        self.assertEqual(KG.seed().lookup("in", "d")[0][0], "indirect")

    def test_final_graph(self):
        kg = KG.load()
        self.assertEqual({l for l, _ in kg.lookup("zad")}, {"tad"})
        self.assertGreater(kg.stats()["edges"], 10000)

    def test_unknown_tag(self):
        with self.assertRaises(FileNotFoundError):
            KG.load("no-such-graph")


class Agent(unittest.TestCase):
    def test_answers_one_line_per_form(self):
        self.assertEqual(team.answers('1. {"numéro": "bri"}\n2. "tad"')["2"], "tad")

    def test_answers_one_object(self):
        self.assertEqual(team.answers('{"1": "tad", "2": null}'), {"1": "tad", "2": None})


    def test_react_loop_must_conclude(self):
        """Real MCP server, false LLM that repeats the same call until it is only given give_lemma."""
        class Llm:
            model = "test"

            def call_tool(self, messages, tools, only=None):
                return {"tool": only, "args": {"lemma": "tad"}} if only else {"tool": "demutate", "args": {"form": "zad"}}

        with tempfile.TemporaryDirectory() as logs, mock.patch.object(react, "LOG", logs):
            lemma, steps = react.solve_all([("zad", "e zad")], Llm())[0]
        self.assertEqual((lemma, len(steps)), ("tad", 4))
        self.assertIn('"radical": "tad"', steps[0]["observation"])


class Data(unittest.TestCase):
    def test_splits_cover_the_treebank_once(self):
        ids = sorted(i for a, b in SPLITS.values() for i in range(a, b))
        self.assertEqual(ids, list(range(len(load_ud()[0]))))

    def test_dictionary_lines(self):
        self.assertEqual(entries([("zad", "tad"), ("ket", "ket")], {"tad": ["père"]}), "- zad = tad : père\n")


if __name__ == "__main__":
    unittest.main()
