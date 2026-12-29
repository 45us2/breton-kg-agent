"""Corpus-backed tools used by the agent, the lemmatiser and the MCP server."""
import os
from .corpus import norm
from .rules import ENDS, INF, MUT, SUF


def demutate(form, freq):
    """Possible radicals of a mutated form, with mutation type and corpus frequency."""
    f = norm(form)
    c = [(f, "aucune")] + [(r + f[len(m):], rule) for m, r, rule in MUT if f.startswith(m)]
    return [(r, rule, freq[r]) for r, rule in c]


def strip_suffix(form, freq):
    """Possible bases after removing a plural suffix, with corpus frequency."""
    f = norm(form)
    return [(f[:-len(s)], rule, freq[f[:-len(s)]]) for s, rule in SUF if f.endswith(s) and len(f) > len(s) + 1]


def verb_candidates(form, freq, k=4):
    """Infinitives that the form could inflect (demutation + ending swap), attested at least twice in the corpus."""
    scores = {}
    for f, _, _ in demutate(form, freq):
        for st in [f] + [f[:-len(e)] for e in ENDS if f.endswith(e) and len(f) - len(e) >= 2]:
            for suf in INF:
                c = st + suf
                if c != norm(form) and freq[c] >= 2:
                    scores[c] = freq[c]
    return sorted(scores, key=scores.get, reverse=True)[:k]


def related(form, lemma, freq):
    """The lemma must share the start of the form or of one of its demutated radicals (3 letters, or the whole lemma
    if shorter): this rejects answers given to the wrong word (ket -> eur) and keeps hag -> ha, baleadennoù -> baleadenn."""
    l = norm(lemma)
    return any(len(os.path.commonprefix([l, r])) >= min(3, len(l)) for r, _, _ in demutate(form, freq))
