"""Gold data (UD_Breton-KEB) and raw corpus (Breton Wikipedia, filtered against the UD sentences)."""
import collections, os, re, urllib.request

DATA = os.environ.get("BKG_DATA", "data")
UD_URL = "https://raw.githubusercontent.com/UniversalDependencies/UD_Breton-KEB/master/br_keb-ud-test.conllu"
SPLITS = {"dev": (0, 50), "test": (50, 250), "check": (250, 300), "dev2": (300, 400), "held": (400, 884)}


def norm(w):
    return str(w).lower().replace("’", "'")


def _fetch(path, url):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return open(path, encoding="utf-8").read()


def load_ud():
    """Returns (sentences as [(form, lemma)], sentence texts). Punctuation is removed."""
    raw = _fetch(f"{DATA}/br_keb-ud-test.conllu", UD_URL)
    sents = [[(c[1], c[2]) for l in b.split("\n") if (c := l.split("\t"))[0].isdigit() and c[3] != "PUNCT"]
             for b in raw.strip().split("\n\n")]
    texts = [l[9:].strip() for l in raw.split("\n") if l.startswith("# text = ")]
    return sents, texts


def split(name):
    a, b = SPLITS[name]
    return load_ud()[0][a:b]


class Corpus:
    def __init__(self, n_articles=3000):
        path = f"{DATA}/corpus.txt"
        if not os.path.exists(path):
            from datasets import load_dataset
            ud_texts = load_ud()[1]
            wiki = load_dataset("wikimedia/wikipedia", "20231101.br", split="train", streaming=True)
            paras = [p for art in wiki.take(n_articles) for p in art["text"].split("\n")
                     if len(p) > 40 and not any(t in p for t in ud_texts)]   # leakage filter
            os.makedirs(DATA, exist_ok=True)
            open(path, "w", encoding="utf-8").write("\n".join(paras))
        self.paras = open(path, encoding="utf-8").read().split("\n")
        self.freq = collections.Counter(norm(w) for p in self.paras for w in re.findall(r"\w+(?:['’]\w+)*", p))

    def examples(self, word, n=3):
        return [p[:200] for p in self.paras if re.search(rf"\b{re.escape(word)}\b", p, re.I)][:n]
