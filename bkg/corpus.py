"""Gold data (UD_Breton-KEB) and raw corpus (Breton Wikipedia, filtered against the UD sentences)."""
import collections, gzip, json, os, re, ssl, urllib.request
import certifi

DATA = os.environ.get("BKG_DATA", "data")
UD_URL = "https://raw.githubusercontent.com/UniversalDependencies/UD_Breton-KEB/master/br_keb-ud-test.conllu"
SPLITS = {"dev": (0, 50), "test": (50, 250), "check": (250, 300), "dev2": (300, 400), "held": (400, 884)}


def norm(w):
    return str(w).lower().replace("’", "'")


def _fetch(path, url):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        context = ssl.create_default_context()
        context.load_verify_locations(certifi.where())        # Python on macOS comes without certificates
        with urllib.request.urlopen(url, context=context) as r:
            data = r.read()
        with open(path, "wb") as f:                           # only once the download is complete
            f.write(data)
    with open(path, encoding="utf-8") as f:
        return f.read()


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


def words(text):
    return [norm(w) for w in re.findall(r"\w+(?:['’]\w+)*", text)]


class Corpus:
    """Breton Wikipedia. By default 3,000 articles (graphs up to v3.3); full=True: all of them (graph "team").
    The word counts of the full corpus are kept in data/freq_full.json.gz, its text is downloaded again if needed."""

    def __init__(self, n_articles=3000, full=False):
        self.path, self.n, self.full, self._paras = f"{DATA}/corpus{'_full' * full}.txt", n_articles, full, None
        cache = f"{DATA}/freq_full.json.gz"
        if full and os.path.exists(cache):
            self.freq = collections.Counter(json.load(gzip.open(cache, "rt", encoding="utf-8")))
            return
        self.freq = collections.Counter(w for p in self.paras for w in words(p))
        if full:                                             # rare forms are mostly noise in the full corpus
            self.freq = collections.Counter({w: c for w, c in self.freq.items() if c >= 3})
            with gzip.open(cache, "wt", encoding="utf-8") as f:
                json.dump(self.freq, f, ensure_ascii=False)

    @property
    def paras(self):
        if self._paras is None:
            if not os.path.exists(self.path):
                self.download()
            self._paras = open(self.path, encoding="utf-8").read().split("\n")
        return self._paras

    def download(self):
        from datasets import load_dataset
        print("Downloading Breton Wikipedia...", flush=True)
        wiki = load_dataset("wikimedia/wikipedia", "20231101.br", split="train", streaming=True)
        ud = load_ud()[1]
        if self.full:                                        # leakage filter that ignores case and punctuation
            keys = collections.defaultdict(list)
            for t in map(words, ud):
                if len(t) >= 4:
                    keys[tuple(t[:4])].append(t)

            def leak(p):
                w = words(p)
                return any(w[i:i + len(t)] == t for i in range(len(w) - 3) for t in keys.get(tuple(w[i:i + 4]), ()))
        else:
            wiki, leak = wiki.take(self.n), lambda p: any(t in p for t in ud)
        os.makedirs(DATA, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("\n".join(p for art in wiki for p in art["text"].split("\n") if len(p) > 40 and not leak(p)))

    def examples(self, word, n=3):
        return [p[:200] for p in self.paras if re.search(rf"\b{re.escape(word)}\b", p, re.I)][:n]

    def contexts(self, wanted):
        """{form: a short sentence that contains it}, in one pass over the corpus."""
        out, left = {}, set(wanted)
        for p in self.paras:
            if not left:
                break
            for s in re.split(r"(?<=[.!?])\s+", p):
                w = words(s)
                if 4 <= len(w) <= 25:
                    for x in left.intersection(w):
                        out[x] = s.strip()
                    left -= out.keys()
        return out
