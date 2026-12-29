"""Hand-written seed knowledge.

Mutations, endings and paradigms: standard Breton grammar. Lemma conventions (an, un, prpers, indirect): the KEB treebank's
own choices, noted on the dev sentences; the UD guidelines for Breton do not describe them."""

# Initial consonant mutations, read in reverse: (mutated prefix, radical prefix, mutation type)
MUT = [("c'h", "g", "douce"), ("c'h", "k", "spirante"), ("kw", "gw", "dure"), ("w", "gw", "douce"), ("g", "k", "douce"),
       ("d", "t", "douce"), ("b", "p", "douce"), ("z", "d", "douce"), ("z", "t", "spirante"), ("v", "b", "douce"),
       ("v", "m", "douce"), ("f", "p", "spirante"), ("p", "b", "dure"), ("t", "d", "dure"), ("k", "g", "dure")]

# Plural suffixes
SUF = [("ioù", "pluriel"), ("où", "pluriel"), ("ed", "pluriel"), ("ien", "pluriel")]

# Verbal endings (finite forms and participle) and infinitive endings
ENDS = sorted("et an ez omp it ont er en es e emp ec'h ent is as jomp joc'h jont in i o imp ot int fen fes fe femp fent "
              "jen jes je jemp jent".split(), key=len, reverse=True)
INF = ["añ", "iñ", "at", "out", "al", "ezh", ""]
VERB_ENDS = ("et", "ont", "omp", "as", "fe", "je", "int", "imp", "ent", "it", "an")

# Irregular verbs (grammar)
PARADIGMS = {
    "bezañ": "eo, emañ, emaon, emaout, emaomp, emaoc'h, emaint, on, out, omp, oc'h, int, eur, zo, oa, oan, oas, oamp, oac'h, oant, oad, edo, edon, edomp, edoc'h, edont, vez, bez, vezan, vezez, vezomp, vezont, vezer, veze, vin, vi, vo, vimp, viot, vint, bin, bo, vefe, vefen, vefemp, vefent, befe, vije, vijen, vijemp, vijent, bije, bout",
    "kaout": "am eus, em eus, ac'h eus, ez peus, en deus, he deus, hon eus, hor beus, hoc'h eus, o deus, am boa, em boa, az poa, en doa, he doa, en devoa, he devoa, hor boa, ho poa, o doa, o devoa, am bo, en devo, he devo, hor bo, o devo, am befe, en defe, he defe, am bije, en dije, he dije",
    "ober": "ra, ran, rez, reomp, rit, reont, reer, rae, raen, raes, raemp, raent, rin, ri, raio, raimp, reot, raint, rafe, rafen, raje, rajen, gra, graet, grit, greomp",
    "mont": "aet, aio, aimp, aint, eomp, eont, aen, aes, aemp, aent, afe, afen, aje, ajen, kea, kit",
    "gouzout": "ouzon, ouzout, oar, ouzomp, ouzoc'h, ouzont, ouzer, ouie, ouien, ouient, gouie, ouezo, gouezo, ouezin, oufe, goufe, gouzon, goar",
    "dont": "deu, deuan, deuez, deuomp, deuit, deuont, deue, deuin, deuio, deufe, deuje, deuet, deut",
}

# Lemma conventions of the KEB treebank, seen on dev
CONV = {"ar": "an", "al": "an", "r": "an", "'r": "an", "ur": "un", "ul": "un", "n'": "ne", "d'": "da",
        "d": "da", "de": "da", "dezh": "da", "me": "prpers", "te": "prpers", "eñ": "prpers", "ni": "prpers", "c'hwi": "prpers"}
PREP = {"d", "de", "dezh", "gan", "ganeo", "ouzh", "diouzh", "war", "dirak", "evit"}   # stems of conjugated prepositions
PERS_SUF = {"in", "it", "añ", "i", "o", "omp", "oc'h", "on", "out", "eoc'h"}          # their personal endings -> "indirect"
