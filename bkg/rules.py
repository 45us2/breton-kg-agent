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

# ---- Added for the second agent (bkg/team.py); graph v3.3 and the first seed do not use what follows ----

# Full tables of the irregular verbs (Wikipedia "Breton grammar" and displeger.bzh), radical forms only: KG.seed(full=True) adds the
# mutated ones. Forms of three letters or fewer are left out, as most are also function words (an, it, in, is...).
TABLES = {
    "bezañ": ("b", "v p", "bezan bezez bezomp bezit bezont bezer bezin bezi bezo bezimp bezot bezoc'h bezint bezor bezen bezes beze "
              "bezemp bezec'h bezent bezed bimp biot bioc'h bint boen boes boemp boec'h boent boed befen befes befe befemp befec'h "
              "befent befed befet befomp befont befer bijen bijes bije bijemp bijec'h bijent bijed bezet edod edos emeur"),
    "ober": ("g", "- c'h", "gran grez graez gra greomp grit greont greer graen graes grae graemp graec'h graent graed gris grejon grejout "
             "greas grejomp grejoc'h grejont grejod grin gri gray graio graimp greot greoc'h graint greor grafen grafes grafe "
             "grafemp grafec'h grafent grafed grajen grajes graje grajemp grajec'h grajent grajed graet"),
    "dont": ("d", "z t", "deuan deuez deuomp deuit deuont deuer deuen deues deue deuemp deuec'h deuent deued deuis deujout deuas deujomp "
             "deujoc'h deujont deujod deuin deui deuio deuy deuimp deuot deuoc'h deuint deuor deufen deufes deufe deufemp "
             "deufec'h deufent deufed deufer deujen deujes deuje deujemp deujec'h deujent deujed deuet"),
    "mont": ("", "", "yelo yafe yaje aemp aec'h aent aeed eomp eont ejon ejout ejomp ejoc'h ejont ejod aimp eoc'h aint afen afes "
             "afemp afec'h afent afed afer ajen ajes ajemp ajec'h ajent ajed ya vont"),
    "gouzout": ("g", "- c'h k", "gouzon goar gouzomp gouzoc'h gouzont gouzer gouien gouies gouie gouiemp gouiec'h gouient gouied "
                "gouezis gouejout gouezas gouejomp gouejoc'h gouejont gouejod gouezin gouezi gouezo gouezimp gouezot gouezoc'h "
                "gouezint gouezor goufen goufes goufe goufemp goufec'h goufent goufed gouijen gouijes gouije gouijemp gouijec'h "
                "gouijent gouijed gouezet gouezomp gouezit gouezent"),
}
NOT_VERBS = {"poent", "c'hoar"}                           # mutated table forms that are common nouns (point, sister)

# Irregular plurals (Wikipedia, Wikibooks, basic vocabulary lists; kezeg, yer, parkeier and Breizhiz were noted on the development splits)
PLURALS = {"tud": "den", "bugale": "bugel", "breudeur": "breur", "mibien": "mab", "gwragez": "gwreg", "kon": "ki", "chas": "ki",
           "listri": "lestr", "kestell": "kastell", "mein": "maen", "brini": "bran", "tiez": "ti", "saozon": "saoz",
           "kezeg": "marc'h", "yer": "yar", "parkeier": "park", "breizhiz": "breizhad"}

# More conventions of the treebank, noted on the development splits (dev, dev2, check) only
MORE_CONV = {"hag": "ha", "hor": "hon", "ez": "e", "va": "ma", "am": "ma", "n": "an", "'n": "un", "'ni": "hini", "hi": "prpers",
             "anezhañ": "direct", "anezho": "direct", "anezhi": "direct", "diout": "diouzh", "ve": "bezañ"}
