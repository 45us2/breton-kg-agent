"""Second graph-building agent: a proposer, a verifier and a judge, three roles of the same small LLM.

1. The tools compute the options of each form (all rules together, whole Breton Wikipedia). "Risky" forms are those where the
   counts say nothing: mutated words more frequent than their radical (gein, from kein), finite verb forms (chomo).
2. Proposer: gives a lemma freely. The decisions of graph v3.3 are reused as its answers.
3. Verifier: does not see that answer; picks one numbered option, with a corpus sentence as context.
4. They agree: their answer is kept. They disagree: the most frequent option of the tools is taken, except for risky forms,
   where a judge (third role) chooses between the two answers.
5. Corpus check, then chains are followed to the end (zad -> dad -> tad). A lemma that nobody has examined yet goes
   through the same steps in the next round, until nothing new appears.
Every answer is written to logs/team.jsonl, so an interrupted run resumes where it stopped, and a complete one is replayed
without any request. (That file also holds the judge's answers on the other disagreements: on the development splits they were
no better than the frequencies, so they are not used.)

    python -m bkg.team            # builds the graph, then scores it on the development splits only
"""
import argparse, functools, json, os, re, threading
from concurrent.futures import ThreadPoolExecutor
from .agent import mutation_candidates, plural_candidates
from .corpus import Corpus, norm, split
from .evaluate import hints, rules_pred
from .kg import KG
from .llm import LOG, LLM, parse_json
from .rules import ENDS, SUF, VERB_ENDS
from .tools import demutate, related, verb_candidates

TAG, PATH, BATCH, WORKERS = "team-llama8b", f"{LOG}/team.jsonl", 25, 8
LEMMA = ("Le lemme d'un mot breton est l'infinitif pour un verbe, le singulier pour un nom, et toujours la forme sans mutation "
         "initiale. Un mot-outil, un nom propre, un adjectif ou un nom singulier non muté est déjà son propre lemme. ")
PROMPTS = {
    "proposer": LEMMA + "Donne le lemme de chaque forme numérotée. Les candidats viennent d'un outil automatique et peuvent tous "
                "être faux. Si la forme est déjà un lemme, réponds null. Réponds uniquement par un objet JSON "
                "{\"numéro\": \"lemme\" ou null}.\n\n",
    "verifier": LEMMA + "Pour chaque forme numérotée, lis la phrase et choisis le bon lemme parmi les options. Réponds 0 si la forme est "
                "déjà son propre lemme ou si aucune option ne convient. Entre une option encore mutée et sa forme non mutée, "
                "choisis la non mutée. Réponds uniquement par un objet JSON {\"numéro\": numéro de l'option}.\n\n",
    "judge": LEMMA + "Deux linguistes ne sont pas d'accord sur le lemme de ces formes. Pour chaque forme numérotée, lis la phrase et "
             "choisis la bonne réponse, A ou B. Réponds uniquement par un objet JSON {\"numéro\": \"A\" ou \"B\"}.\n\n"}


def options(w, freq):
    """Every lemma that the rules allow for this form, whatever the rule."""
    out = plural_candidates(w, freq) if any(w.endswith(s) for s, _ in SUF) else []
    out += mutation_candidates(w, freq, hard=False) + (verb_candidates(w, freq) if w.endswith(VERB_ENDS) else [])
    return [c for c in dict.fromkeys(out) if c != w][:6]


def risky_options(w, freq):
    """For forms without options: radicals up to ten times rarer than the form, and infinitives for every verb ending."""
    out = [r for r, rule, n in demutate(w, freq)[1:] if rule != "dure" and n >= 5 and 10 * n >= freq[w]]
    return [c for c in dict.fromkeys(out + (verb_candidates(w, freq) if w.endswith(tuple(ENDS)) else [])) if c != w][:6]


def answers(raw):
    """{number: answer}. Llama often writes one line per form, such as 3. {"numéro": "bri"}, instead of one JSON object."""
    out = {}
    for k, v in re.findall(r"(?m)^\s*(\d+)\s*[.):]\s*(.+?)[,;]?\s*$", raw):
        try:
            out[k] = json.loads(v)
        except ValueError:
            pass
    return out or parse_json(raw)


def rule_of(w, lemma, freq):
    return ("mutation" if lemma in [r for r, _, _ in demutate(w, freq)] else
            "pluriel" if lemma in plural_candidates(w, freq) else "flexion verbale")


class Team:
    def __init__(self, corpus):
        self.corpus, self.freq, self.lock = corpus, corpus.freq, threading.Lock()
        self.seed, self.opts, self.risky, self.ctx = KG.seed(full=True), {}, set(), {}
        self.said = {r: {} for r in PROMPTS}                      # role -> {form: lemma}; the form itself = "already a lemma"
        for tag in ("v3.2-llama8b", "v3.3-llama8b"):              # what graph v3.3 already decided
            for d in map(json.loads, filter(str.strip, open(f"{LOG}/agent_log_{tag}.jsonl", encoding="utf-8"))):
                self.said["proposer"][d["form"]] = norm(d["choice"]) if d["accepted"] else d["form"]
        if os.path.exists(PATH):
            for d in map(json.loads, filter(str.strip, open(PATH, encoding="utf-8"))):
                self.said[d["role"]][d["form"]] = d["lemma"]

    @functools.cached_property
    def llm(self):                                                # created on the first request: a replay needs no API key
        return LLM()

    def line(self, role, i, w):
        n = lambda x: f"{x} ({self.freq[x]})"
        ctx = f" dans « {self.ctx[w]} »" if role != "proposer" and w in self.ctx else ""
        if role == "proposer":
            return f"{i}. {n(w)} ; candidats : {', '.join(map(n, self.opts[w]))}"
        if role == "verifier":
            return f"{i}. {n(w)}{ctx} ; options : 0 = déjà un lemme, " + ", ".join(f"{k} = {n(o)}" for k, o in enumerate(self.opts[w], 1))
        a, b = self.pair(w)
        return f"{i}. {n(w)}{ctx} ; A = {n(a)}, B = {n(b)}"

    def pair(self, w):
        """The two answers, in an order that depends on the form, so that a judge who prefers A favours nobody."""
        ab = [self.said["proposer"][w], self.said["verifier"][w]]
        return ab if sum(map(ord, w)) % 2 else ab[::-1]

    def read(self, role, w, ans):
        """The answer as a lemma, or None if it is unusable."""
        if isinstance(ans, (list, dict)) and len(ans) == 1:       # ["lemma"] or {"lemme": "lemma"}
            ans = list(ans.values() if isinstance(ans, dict) else ans)[0]
        if role == "proposer":
            return w if ans is None else norm(ans).strip() if isinstance(ans, str) and ans.strip() else None
        if role == "verifier":
            k = int(ans) if str(ans).strip().isdigit() else -1
            return ([w] + self.opts[w])[k] if 0 <= k <= len(self.opts[w]) else None
        return dict(zip("AB", self.pair(w))).get(str(ans).strip().upper()[:1])

    def ask(self, role, words):
        """One request for a batch; returns the forms left without a usable answer."""
        res = answers(self.llm.ask(PROMPTS[role] + "\n".join(self.line(role, i, w) for i, w in enumerate(words, 1)), 1500))
        got = {w: l for i, w in enumerate(words, 1) if str(i) in res and (l := self.read(role, w, res[str(i)]))}
        with self.lock, open(PATH, "a", encoding="utf-8") as f:
            for w, l in got.items():
                self.said[role][w] = l
                f.write(json.dumps({"role": role, "form": w, "options": self.opts[w], "lemma": l, "model": self.llm.model},
                                   ensure_ascii=False) + "\n")
            self.done += 1
            if self.done % 40 == 0:
                print(f"  {role}: {self.done * BATCH} forms sent", flush=True)
        return [w for w in words if w not in got]

    def run(self, role, words):
        todo = [w for w in words if w not in self.said[role]]
        print(f"{role}: {len(todo)} forms to go ({len(words) - len(todo)} already answered)", flush=True)
        self.done = 0
        for _ in range(2):                                        # forms without a usable answer are asked once more
            with ThreadPoolExecutor(WORKERS) as pool:
                left = pool.map(lambda k: self.ask(role, todo[k:k + BATCH]), range(0, len(todo), BATCH))
                todo = [w for batch in left for w in batch]
        if todo:
            print(f"{role}: no usable answer for {len(todo)} forms, taken as lemmas")
            with open(PATH, "a", encoding="utf-8") as f:
                for w in todo:
                    self.said[role][w] = w
                    f.write(json.dumps({"role": role, "form": w, "options": self.opts[w], "lemma": w, "unusable": True},
                                       ensure_ascii=False) + "\n")

    def select(self, n=None):
        """The forms to examine: seen at least three times, not in the seed, and for which the rules propose something."""
        known, words = set(self.seed.G), dict.fromkeys(self.said["proposer"])
        words.update(dict.fromkeys(w for w, c in self.freq.most_common() if c >= 3 and not any(ch.isdigit() for ch in w)))
        for w in words:
            if n and len(self.opts) >= n:
                break
            if w not in known and (o := options(w, self.freq) or risky_options(w, self.freq)):
                self.opts[w] = o
                if not options(w, self.freq):
                    self.risky.add(w)
        return list(self.opts)

    def build(self, n=None):
        new, known = self.select(n), set(self.seed.G)
        print(f"{len(new)} forms, {len(self.risky)} of them risky")
        for turn in range(1, 4):
            print(f"\nRound {turn}: {len(new)} forms", flush=True)
            P, V, J = self.said.values()
            if waiting := {w for w in new if w not in V or w in self.risky and w not in J and P.get(w) != V[w]}:
                self.ctx.update(self.corpus.contexts(waiting))    # needs the text of the corpus, not included in the repository
            self.run("proposer", new)
            self.run("verifier", new)
            self.run("judge", [w for w in new if w in self.risky and self.said["proposer"][w] != self.said["verifier"][w]])
            new = [l for l in {self.final(w) for w in self.opts} if l not in self.opts and l not in known and (o := options(l, self.freq))
                   and not self.opts.update({l: o})]
            if not new:
                break

    def final(self, w, how="team"):
        """how: "team"; one role alone ("proposer", "verifier"); "tools" = ablation, what the tools would do without any LLM."""
        p, v = self.said["proposer"].get(w, w), self.said["verifier"].get(w, w)
        top = max(self.opts[w], key=lambda c: self.freq[c])
        l = {"proposer": p, "verifier": v, "tools": w if w in self.risky else top,
             "team": p if p == v else self.said["judge"].get(w, w) if w in self.risky else top}[how]
        return l if l in self.opts[w] or self.freq[l] >= 2 and related(w, l, self.freq) else w

    def graph(self, how="team"):
        kg = KG.seed(full=True)
        link = {w: l for w in self.opts if (l := self.final(w, how)) != w}
        for w, l in link.items():
            path = {w}
            while l in link and l not in path:                    # follow the chain, without going round in circles
                path.add(l)
                l = link[l]
            l = resolve(l, self.seed)
            if l != w:
                kg.add(w, l, rule_of(w, l, self.freq), "agent")
        kg.G.graph["examined"] = sorted(w for w in self.opts if w in self.said["proposer"])   # already judged
        return kg


def resolve(w, kg):
    """The lemma of w in the graph if it has exactly one, other than a pronoun label (direct, indirect, prpers); else w."""
    found = {l for l, _ in kg.lookup(w)} - {"direct", "indirect", "prpers"}
    return found.pop() if len(found) == 1 else w


def analyse(w, kg, freq):
    """A form without link that the agent never examined is analysed on the spot with the same tools, without the LLM."""
    if w[0] in "-'" and len(w) > 2 and w not in kg.G:             # -me, 'zo: the word without its hyphen or apostrophe
        found = kg.lookup(w[1:])
        return found[0][0] if len(found) == 1 else w[1:]
    if w in kg.G or w in kg.examined:
        return w
    if w.endswith("oc'h") and len(w) > 6 and freq[w[:-4]] > freq[w]:            # comparative: bravoc'h -> brav
        return w[:-4]
    o = options(w, freq)
    return resolve(max(o, key=lambda c: freq[c]), kg) if o else w


def predict(forms, kg, freq=None):
    pred = rules_pred(forms, hints(forms, kg))
    return pred if freq is None else [analyse(norm(f), kg, freq) if p == norm(f) else p for f, p in zip(forms, pred)]


def score(kg, name, freq=None):
    part = split(name)
    ok = sum(norm(p) == norm(g) for s in part for p, (_, g) in zip(predict([f for f, _ in s], kg, freq), s))
    return ok, sum(map(len, part))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, help="number of forms to examine (default: all)")
    n = ap.parse_args().n
    corpus = Corpus(full=True)
    team = Team(corpus)
    team.build(n)
    team.graph().save(TAG)
    team.graph("tools").save("team-tools")                        # ablation without any LLM
    print(f"\n{'development splits only':34}" + "".join(f"{s:>8}" for s in ("dev", "dev2", "check", "all")))
    graphs = [("graph v3.3", KG.load("v3.3-llama8b")), ("seed of this agent", team.seed), ("tools without LLM", team.graph("tools"))] + [(h, team.graph(h)) for h in ("proposer", "verifier", "team")]
    for name, kg in graphs:
        for fly in (None, corpus.freq):
            s = [score(kg, x, fly) for x in ("dev", "dev2", "check")]
            s.append([sum(x) for x in zip(*s)])
            print(f"{name + (' + unknown words' if fly else ''):34}" + "".join(f"{a / b:>8.1%}" for a, b in s))
