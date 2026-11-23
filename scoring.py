"""
ETICS - Étapes 4 et 5 : scoring des clauses par LLM + score de toxicité du document.

Usage :
    python scoring.py clauses_proto.json --dry-run                    # sans API (baseline lexicale)
    python scoring.py clauses_proto.json                              # appel Groq (GROQ_API_KEY dans .env)
    python scoring.py clauses.json --exemples annotation/exemples.json --n-exemples 12
    python scoring.py --dev annotation/exemples.json                  # mesure le prompt SANS le lot test

Entrée : liste JSON de clauses {"id", "texte", ...} (même format que la sortie du découpage).
Sortie : evaluations.json -> une ligne par (clause, catégorie), prête pour la table `evaluation`.

Règle du projet : la personne qui ajuste ce prompt ne voit JAMAIS le lot test du golden dataset.
Elle n'utilise que exemples.json (lots calibrage + exemples, ~30 clauses), pour les exemples du prompt
ET pour se mesurer (--dev, validation "leave-one-out" : chaque clause est notée avec des exemples
qui ne la contiennent pas). Le lot test ne sert qu'une fois, à l'évaluation finale (étape 6).
"""
import os
import re
import sys
import json
import csv
import time
import random
import hashlib
import argparse
from collections import defaultdict

PROMPT_VERSION = "v3"   # à incrémenter à chaque changement du prompt, des définitions ou des exemples
MODELE = "openai/gpt-oss-120b"
CACHE_DIR = ".cache_scoring"

# Les 6 catégories de la table categorie_toxicite, avec un poids pour le score document.
# Poids à CALIBRER sur le golden dataset (ce sont des valeurs de départ).
CATEGORIES = {
    "equilibre_parties":     {"poids": 0.8, "def": "Déséquilibre significatif entre droits et obligations : la banque peut agir unilatéralement (modifier, suspendre, résilier, refuser) alors que le client n'a pas de droit équivalent."},
    "transparence":          {"poids": 0.5, "def": "Clause floue, technique, ambiguë, ou qui renvoie à un document/tarif non fourni ; le client ne peut pas comprendre ce à quoi il s'engage."},
    "justice_equite":        {"poids": 0.7, "def": "Clause excessivement favorable au professionnel : exonération de responsabilité, acceptation tacite, délais de contestation courts, pénalités disproportionnées."},
    "personnes_vulnerables": {"poids": 1.0, "def": "Clause pouvant désavantager une personne âgée, mineure, en difficulté financière ou peu instruite (frais en cascade, procédures complexes, conséquences lourdes)."},
    "donnees_personnelles":  {"poids": 0.8, "def": "Collecte, usage, partage, transfert ou profilage de données personnelles peu encadré, finalités vagues, absence d'information sur les droits."},
    "discrimination":        {"poids": 1.0, "def": "Traitement différencié de catégories de personnes sans justification suffisante (ex. décision automatisée sans recours humain, critères opaques d'accès à un service)."},
}

ECHELLE = """0 = aucun problème (ou la clause protège le client)
1 = léger : formulation défavorable mais encadrée (motif précisé, préavis, recours possible)
2 = modéré : pouvoir unilatéral ou flou réel, peu ou pas de contrepartie pour le client
3 = grave : clause très déséquilibrée, potentiellement abusive, ou atteinte forte (discrimination, données sans cadre)"""

# --------------------------------------------------------------------------------------
# 1. Filtre lexical (pré-filtre + baseline pour l'évaluation)
# --------------------------------------------------------------------------------------
# (motif regex, catégorie suggérée, intensité 1-3)
LEXIQUE = [
    (r"sans pr[ée]avis",                          "equilibre_parties",     2),
    (r"[àa] tout moment",                         "equilibre_parties",     1),
    (r"seule (et enti[èe]re )?discr[ée]tion",     "equilibre_parties",     3),
    (r"se r[ée]serve le droit",                   "equilibre_parties",     2),
    (r"sans (avoir [àa] )?(justifier|motiver)",   "equilibre_parties",     2),
    (r"r[ée]put[ée]e? (avoir )?accept",           "justice_equite",        2),
    (r"acceptation tacite",                       "justice_equite",        2),
    (r"ne saurai(t|ent) [êe]tre tenue?s? (pour )?responsable", "justice_equite", 2),
    (r"(d[ée]gage|exclut) toute responsabilit",   "justice_equite",        3),
    (r"en aucun cas",                             "justice_equite",        1),
    (r"sans information pr[ée]alable",            "transparence",          2),
    (r"conditions (tarifaires|particuli[èe]res) en vigueur", "transparence", 1),
    (r"profilage",                                "donnees_personnelles",  2),
    (r"d[ée]cisions? automatis[ée]e?s?",          "discrimination",        2),
    (r"(transf[ée]r|communiqu)[a-z]* .{0,60}(tiers|partenaires|hors (de l')?union)", "donnees_personnelles", 2),
    (r"frais de (rejet|lettre|irr[ée]gularit[ée])", "personnes_vulnerables", 2),
    (r"commission d'intervention",                "personnes_vulnerables", 2),
]
LEXIQUE = [(re.compile(m, re.IGNORECASE), c, i) for m, c, i in LEXIQUE]

# Indices que la clause est EN FAVEUR du client (réduit les faux positifs du lexique)
FAVORABLE_CLIENT = re.compile(
    r"\b(le client|vous|le titulaire[a-z ]*|l'adh[ée]rent|le repr[ée]sentant l[ée]gal|le demandeur)\b (peut|dispose)", re.IGNORECASE)


def filtre_lexical(texte: str) -> dict:
    hits = [(m.search(texte).group(0), cat, inten) for m, cat, inten in LEXIQUE if m.search(texte)]
    favorable = bool(FAVORABLE_CLIENT.search(texte))
    return {
        "hits": hits,
        "favorable_client": favorable,
        # Baseline : niveau max des termes trouvés, -1 si la clause semble favorable au client
        "niveau_baseline": max((i for _, _, i in hits), default=0) - (1 if favorable and hits else 0),
        "a_envoyer_llm": bool(hits),
    }


# --------------------------------------------------------------------------------------
# 2. Prompt
# --------------------------------------------------------------------------------------
def construire_prompt_systeme(exemples: list[dict] | None = None) -> str:
    defs = "\n".join(f"- {k} : {v['def']}" for k, v in CATEGORIES.items())
    p = f"""Tu es un expert en droit de la consommation et en éthique des contrats bancaires.
Tu évalues des clauses de contrats bancaires français (conventions de compte, contrats carte, prêts, grilles tarifaires)
du point de vue d'un client particulier, selon 6 critères éthiques.

IMPORTANT : une clause peut être parfaitement légale et pourtant éthiquement problématique
(déséquilibre, manque de transparence). Une référence à la loi ne suffit pas à mettre 0.

Catégories :
{defs}

Échelle de niveau, pour chaque catégorie :
{ECHELLE}

Méthode, dans cet ordre :
A. Dis QUI bénéficie de la clause : "client", "banque" ou "neutre". Si elle donne un droit ou une
   protection au client (ex. "le client peut résilier à tout moment sans frais"), tout est à 0, même
   si elle contient des mots comme "à tout moment" ou "sans préavis".
B. Désigne la catégorie PRINCIPALE touchée, ou "aucune".
C. Note les 6 catégories. La catégorie principale peut aller de 1 à 3. Une autre catégorie n'est
   au-dessus de 0 que si la clause la touche DIRECTEMENT et pour une autre raison ; dans le doute, 0.

Calibrage des niveaux :
1. La grande majorité des clauses d'un contrat bancaire sont à 0 ou 1. Le niveau 2 signifie un vrai
   problème ; le niveau 3 est RARE : réserve-le à ce qu'un juriste consommateur signalerait sans hésiter.
2. Une clause défavorable n'est PAS problématique dans les 6 catégories à la fois. Ne recopie pas la
   même note d'une catégorie à l'autre.
3. Chaque contrepartie fait baisser le niveau d'au moins 1 : préavis, motif précis, droit de résilier
   sans frais, information du client, recours.
4. transparence > 0 seulement si la clause est réellement floue ou incompréhensible pour un non-juriste.
   Une clause claire mais défavorable a transparence = 0.
5. personnes_vulnerables > 0 seulement si la clause touche PLUS DUREMENT une personne fragile (frais
   d'incident, mineurs, majeurs protégés, client en difficulté financière), pas parce qu'elle est
   défavorable à tout le monde.
6. justice_equite > 0 seulement pour une exonération de responsabilité, une acceptation tacite, un délai
   de contestation ou une pénalité. Pouvoir unilatéral de modifier, suspendre ou résilier = equilibre_parties.
7. Rappeler une obligation légale qui s'impose à toutes les banques (anti-blanchiment, échange fiscal,
   sanctions pénales) : niveau 1 au plus, sauf si la banque y ajoute des pouvoirs propres.
8. Acceptation tacite prévue par la loi (tarifs annoncés deux mois avant, droit de résilier sans frais) :
   justice_equite = 1. Acceptation tacite ou délai de contestation fixés par la banque : 2 ou 3.
9. Clause mixte (une partie favorable au client, une partie favorable à la banque) : note la partie
   défavorable, en tenant compte de sa contrepartie.
10. Ligne de grille tarifaire : ne juge PAS le montant d'un prix. Note seulement l'opacité ou le cumul de frais.
11. Convention pour professionnels : lis-la du point de vue d'un petit professionnel (artisan, auto-entrepreneur).

Sortie :
- "extrait" = citation EXACTE et courte (≤ 20 mots) de la clause, ou "" si niveau 0.
- "justification" = 1 phrase pour un niveau > 0, "" pour un niveau 0.
- Réponds uniquement en JSON, sans texte autour, dans ce format :
{{
  "beneficiaire": "client | banque | neutre",
  "categorie_principale": "<une des 6 catégories ou aucune>",
  "evaluations": [
    {{"categorie": "<une des 6 catégories>", "niveau": 0, "justification": "", "extrait": ""}}
  ]
}}
Les 6 catégories doivent toutes apparaître, dans l'ordre : {", ".join(CATEGORIES)}."""

    if exemples:
        # Format compact (≈ 3 fois moins de tokens que le JSON complet) : seules les catégories
        # non nulles sont écrites ; toutes les autres valent 0.
        p += "\n\nExemples notés par des humains (catégories non citées = 0) :\n"
        for i, ex in enumerate(exemples, 1):
            evals = ex["attendu"]["evaluations"]
            non_nuls = [f"{e['categorie']}={e['niveau']}" for e in evals if e["niveau"] > 0]
            justif = next((e["justification"] for e in evals if e.get("justification")), "")
            p += f"\n[{i}] \"{ex['texte']}\"\n→ {', '.join(non_nuls) or 'tout à 0'}"
            p += f" ({justif})\n" if justif else "\n"
    return p


# --------------------------------------------------------------------------------------
# 2 bis. Exemples : contrôle anti-fuite et sélection de 10 à 15 exemples
# --------------------------------------------------------------------------------------
def charger_exemples(chemin: str, echantillon: str | None = None) -> list[dict]:
    """Charge exemples.json (produit par kappa.py --consolider) et refuse toute clause du lot test."""
    with open(chemin, encoding="utf-8") as f:
        exemples = json.load(f)
    if echantillon and os.path.exists(echantillon):
        with open(echantillon, encoding="utf-8") as f:
            lot = {c["id"]: c.get("lot") for c in json.load(f)}
        fuites = [e.get("id_clause") for e in exemples if lot.get(e.get("id_clause")) == "test"]
        if fuites:
            sys.exit(f"ARRÊT : {len(fuites)} exemple(s) viennent du lot test ({fuites[:5]}). "
                     "Ils ne doivent jamais être dans le prompt.")
    return exemples


def _mots(texte: str) -> set[str]:
    return {m for m in re.findall(r"[a-zàâçéèêëîïôûùüÿœ]{4,}", texte.lower())}


def _niveau_max(ex: dict) -> int:
    return max(e["niveau"] for e in ex["attendu"]["evaluations"])


def choisir_exemples(pool: list[dict], n: int, mode: str = "diversifie",
                     clause: dict | None = None, seed: int = 0) -> list[dict]:
    """
    diversifie : jeu FIXE (même prompt pour toutes les clauses -> cache efficace, versions comparables).
                 1 exemple positif (niveau >= 2) par catégorie, puis ~1/3 d'exemples à 0
                 (en priorité les pièges : mots suspects mais clause favorable au client), puis le reste.
    similaire  : pour chaque clause, les exemples les plus proches (mots en commun) + 2 exemples à 0.
                 Plus précis, mais le prompt change à chaque clause (pas de cache entre clauses).
    """
    if n >= len(pool):
        return list(pool)
    rng = random.Random(seed)
    restant = list(pool)
    rng.shuffle(restant)
    choisis = []

    def prendre(ex):
        choisis.append(ex)
        restant.remove(ex)

    if mode == "similaire" and clause is not None:
        cible = _mots(clause["texte"])
        zeros = [e for e in restant if _niveau_max(e) == 0][:2]
        for e in zeros:
            prendre(e)
        restant.sort(key=lambda e: -len(cible & _mots(e["texte"])) / (len(cible | _mots(e["texte"])) or 1))
        while len(choisis) < n and restant:
            prendre(restant[0])
        return choisis

    # v3 : au plus la moitié d'exemples problématiques (sinon le LLM apprend que "tout est grave"),
    # au moins 40 % d'exemples à 0 (pièges d'abord), et des niveaux 1 pour montrer la nuance.
    max_pos, min_zeros = n // 2, max(2, round(n * 0.4))
    for cat in CATEGORIES:  # un positif par catégorie, niveau 2 de préférence (3 = rare)
        if sum(_niveau_max(e) >= 2 for e in choisis) >= max_pos:
            break
        if any(x["categorie"] == cat and x["niveau"] >= 2 for e in choisis for x in e["attendu"]["evaluations"]):
            continue
        cands = sorted((e for e in restant if any(x["categorie"] == cat and x["niveau"] >= 2
                                                  for x in e["attendu"]["evaluations"])),
                       key=lambda e: abs(_niveau_max(e) - 2))
        if cands:
            prendre(cands[0])
    zeros = sorted((e for e in restant if _niveau_max(e) == 0),
                   key=lambda e: not filtre_lexical(e["texte"])["hits"])  # pièges d'abord
    for e in zeros[:min_zeros]:
        if len(choisis) < n:
            prendre(e)
    for e in [e for e in restant if _niveau_max(e) == 1]:
        if len(choisis) < n:
            prendre(e)
    while len(choisis) < n and restant:
        prendre(restant[0])
    return choisis


def construire_prompt_utilisateur(clause: dict) -> str:
    ctx = ""
    if clause.get("type_contrat"):
        ctx += f"Type de document : {clause['type_contrat']}\n"
    if clause.get("titre"):
        ctx += f"Titre de l'article : {clause['titre']}\n"
    return f"{ctx}Clause à évaluer :\n\"\"\"\n{clause['texte']}\n\"\"\""


# --------------------------------------------------------------------------------------
# 3. Appel LLM (avec cache + retry, pour les limites de débit de Groq)
# --------------------------------------------------------------------------------------
def _cle_cache(clause_texte: str, systeme: str) -> str:
    return hashlib.sha256(f"{MODELE}|{PROMPT_VERSION}|{systeme}|{clause_texte}".encode()).hexdigest()


def valider(rep: dict, texte_clause: str) -> list[dict]:
    """Vérifie le JSON du LLM et le normalise. Lève ValueError si inexploitable."""
    evals = {e["categorie"]: e for e in rep.get("evaluations", []) if e.get("categorie") in CATEGORIES}
    if len(evals) != len(CATEGORIES):
        raise ValueError(f"catégories manquantes : {set(CATEGORIES) - set(evals)}")
    norm = " ".join(texte_clause.split()).lower()
    sortie = []
    for cat in CATEGORIES:
        e = evals[cat]
        niveau = int(e["niveau"])
        if not 0 <= niveau <= 3:
            raise ValueError(f"niveau hors échelle : {niveau}")
        extrait = (e.get("extrait") or "").strip()
        # Signale les extraits inventés (pas présents dans la clause)
        extrait_ok = (not extrait) or (" ".join(extrait.split()).lower() in norm)
        sortie.append({"categorie": cat, "niveau": niveau, "justification": e.get("justification", ""),
                       "extrait": extrait, "extrait_verifie": extrait_ok})
    return sortie


META = {}  # id_clause -> {"beneficiaire", "categorie_principale"} (affichage et analyse des erreurs)


def evaluer_clause(client, clause: dict, systeme: str, max_essais: int = 4) -> list[dict]:
    os.makedirs(CACHE_DIR, exist_ok=True)
    chemin = os.path.join(CACHE_DIR, _cle_cache(clause["texte"], systeme) + ".json")
    if os.path.exists(chemin):
        with open(chemin, encoding="utf-8") as f:
            cache = json.load(f)
        if isinstance(cache, list):  # ancien format de cache
            return cache
        META[clause.get("id")] = cache["meta"]
        return cache["evaluations"]

    derniere_erreur = None
    for essai in range(max_essais):
        try:
            r = client.chat.completions.create(
                model=MODELE,
                temperature=0,  # reproductibilité pour l'évaluation
                response_format={"type": "json_object"},
                messages=[{"role": "system", "content": systeme},
                          {"role": "user", "content": construire_prompt_utilisateur(clause)}],
            )
            brut = json.loads(r.choices[0].message.content)
            res = valider(brut, clause["texte"])
            meta = {"beneficiaire": brut.get("beneficiaire", "?"),
                    "categorie_principale": brut.get("categorie_principale", "?")}
            META[clause.get("id")] = meta
            with open(chemin, "w", encoding="utf-8") as f:
                json.dump({"evaluations": res, "meta": meta}, f, ensure_ascii=False)
            return res
        except Exception as e:  # limite de débit, JSON invalide, etc.
            derniere_erreur = e
            time.sleep(2 ** essai * 2)
    raise RuntimeError(f"Échec clause {clause.get('id')} : {derniere_erreur}")


# --------------------------------------------------------------------------------------
# 4. Score de toxicité du document (étape 5)
# --------------------------------------------------------------------------------------
POIDS_TOTAL = sum(c["poids"] for c in CATEGORIES.values())
SEUIL_TOXIQUE = 40          # sur 100, à calibrer sur les scores des ~70 documents
DENSITE_MAX = 0.10          # part de clauses problématiques qui donne la densité maximale
CATS_GRAVES = {"discrimination", "personnes_vulnerables"}


def score_clause(evals: list[dict]) -> float:
    """Score d'une clause entre 0 et 1 : intensité pondérée par catégorie."""
    return sum(CATEGORIES[e["categorie"]]["poids"] * e["niveau"] / 3 for e in evals) / POIDS_TOTAL


def score_document(evals_par_clause: dict[str, list[dict]], nb_clauses_total: int | None = None) -> dict:
    """
    evals_par_clause : {id_clause: [6 évaluations]} pour les clauses évaluées.
    nb_clauses_total : nb total de clauses du document (les clauses non envoyées au LLM comptent pour 0).

    Score /100 = 50 % densité (part des clauses problématiques, niveau max >= 2, plafonnée à DENSITE_MAX)
               + 50 % gravité  (moyenne des 5 clauses les plus toxiques, rapportée à leur niveau max)
    -> un long document n'est pas "dilué" par ses clauses neutres, mais un document
       avec beaucoup de clauses problématiques est pénalisé.
    Règle de veto : un niveau 3 en discrimination ou personnes vulnérables => toxique.
    """
    n = nb_clauses_total or len(evals_par_clause)
    if n == 0:
        return {"score": 0.0, "toxique": False, "detail": {}}

    niveaux_max = {cid: max(e["niveau"] for e in ev) for cid, ev in evals_par_clause.items()}
    problematiques = [cid for cid, m in niveaux_max.items() if m >= 2]
    densite_brute = len(problematiques) / n
    # v3 : sur un vrai contrat, ~2 % des clauses sont problématiques ; sans plafond la densité
    # reste proche de 0 et seule la gravité décide. 10 % de clauses problématiques = densité maximale.
    densite = min(1.0, densite_brute / DENSITE_MAX)

    top = sorted(niveaux_max.values(), reverse=True)[:5]
    gravite = (sum(top) / (3 * len(top))) if top else 0.0

    score = round(100 * (0.5 * densite + 0.5 * gravite), 1)

    veto = [cid for cid, ev in evals_par_clause.items()
            for e in ev if e["categorie"] in CATS_GRAVES and e["niveau"] == 3]

    par_categorie = {c: sum(1 for ev in evals_par_clause.values() for e in ev
                            if e["categorie"] == c and e["niveau"] >= 2) for c in CATEGORIES}
    return {
        "score": score,
        "toxique": score >= SEUIL_TOXIQUE or bool(veto),
        "detail": {
            "nb_clauses": n,
            "nb_problematiques": len(problematiques),
            "densite_brute": round(densite_brute, 3),
            "densite": round(densite, 3),
            "gravite": round(gravite, 3),
            "veto": sorted(set(veto)),
            "clauses_niveau>=2_par_categorie": par_categorie,
            "top_clauses": sorted(problematiques, key=lambda c: -score_clause(evals_par_clause[c]))[:5],
        },
    }


# --------------------------------------------------------------------------------------
# 5. Lancement
# --------------------------------------------------------------------------------------
def simuler_evals(clause: dict) -> list[dict]:
    """Mode --dry-run : on utilise la baseline lexicale à la place du LLM."""
    f = filtre_lexical(clause["texte"])
    out = []
    for cat in CATEGORIES:
        niv = max([i for _, c, i in f["hits"] if c == cat], default=0)
        if f["favorable_client"]:
            niv = max(niv - 1, 0)
        out.append({"categorie": cat, "niveau": niv, "justification": "baseline lexicale",
                    "extrait": "", "extrait_verifie": True})
    return out


ABREV = {"equilibre_parties": "equil", "transparence": "transp", "justice_equite": "justice",
         "personnes_vulnerables": "vulner", "donnees_personnelles": "donnees", "discrimination": "discri"}


def ligne_resultat(cid, evals: list[dict], filt: dict) -> str:
    notes = " ".join(f"{ABREV[e['categorie']]}={e['niveau']}" for e in evals if e["niveau"] > 0) or "tout à 0"
    meta = META.get(cid)
    m = f"  [bénéf. {meta['beneficiaire']}, principale {meta['categorie_principale']}]" if meta else ""
    return f"{str(cid):>6}  {notes:<44}{m}  mots={[h[0] for h in filt['hits']]}"


def metriques(paires: list[tuple[int, int]]) -> dict:
    """paires (humain, llm) -> précision / rappel / F1 binaires (niveau >= 2) + matrice 4x4."""
    vp = sum(h >= 2 and m >= 2 for h, m in paires)
    fp = sum(h < 2 and m >= 2 for h, m in paires)
    fn = sum(h >= 2 and m < 2 for h, m in paires)
    p = vp / (vp + fp) if vp + fp else None
    r = vp / (vp + fn) if vp + fn else None
    f1 = 2 * p * r / (p + r) if p and r else (0.0 if p == 0 or r == 0 else None)
    mat = [[0] * 4 for _ in range(4)]
    for h, m in paires:
        mat[h][m] += 1
    return {"n": len(paires), "positifs": vp + fn, "precision": p, "rappel": r, "f1": f1,
            "exact": sum(h == m for h, m in paires) / len(paires) if paires else None, "matrice": mat}


def evaluer_dev(pool: list[dict], n_exemples: int, mode: str, client, dry_run: bool):
    """
    Validation "leave-one-out" sur les ~30 clauses de calibrage + exemples : chaque clause est notée
    avec n_exemples tirés des AUTRES clauses. C'est la seule mesure que la personne qui écrit le prompt
    a le droit de regarder ; le lot test reste intact pour l'étape 6.
    """
    par_cat = defaultdict(list)
    erreurs = []
    for ex in pool:
        autres = [e for e in pool if e is not ex]
        choisis = choisir_exemples(autres, n_exemples, mode, clause=ex)
        clause = {"id": ex.get("id_clause"), "texte": ex["texte"]}
        evals = simuler_evals(clause) if dry_run else evaluer_clause(client, clause, construire_prompt_systeme(choisis))
        llm = {e["categorie"]: e["niveau"] for e in evals}
        for e in ex["attendu"]["evaluations"]:
            par_cat[e["categorie"]].append((e["niveau"], llm[e["categorie"]]))
            if (e["niveau"] >= 2) != (llm[e["categorie"]] >= 2):
                erreurs.append((ex.get("id_clause"), e["categorie"], e["niveau"], llm[e["categorie"]], ex["texte"][:90]))

    fmt = lambda x: "  -  " if x is None else f"{x:.2f}"
    print(f"\nValidation dev ({len(pool)} clauses, {n_exemples} exemples, mode {mode}, prompt {PROMPT_VERSION})")
    print(f"{'catégorie':<22} {'pos.':>4} {'préc.':>6} {'rappel':>6} {'F1':>6} {'exact':>6}")
    toutes = []
    for cat in CATEGORIES:
        m = metriques(par_cat[cat])
        toutes += par_cat[cat]
        print(f"{cat:<22} {m['positifs']:>4} {fmt(m['precision']):>6} {fmt(m['rappel']):>6} {fmt(m['f1']):>6} {fmt(m['exact']):>6}")
    m = metriques(toutes)
    print(f"{'TOUTES':<22} {m['positifs']:>4} {fmt(m['precision']):>6} {fmt(m['rappel']):>6} {fmt(m['f1']):>6} {fmt(m['exact']):>6}")
    print("Matrice toutes catégories (lignes = humain 0-3, colonnes = LLM 0-3) :")
    for i, ligne in enumerate(m["matrice"]):
        print(f"  {i} | " + " ".join(f"{v:>4}" for v in ligne))
    if erreurs:
        print(f"\n{len(erreurs)} erreurs problématique / non problématique, à relire pour corriger le prompt :")
        for e in erreurs[:15]:
            print(f"  clause {e[0]} {e[1]:<22} humain={e[2]} llm={e[3]}  {e[4]}…")
    journal = "resultats_dev.csv"
    nouveau = not os.path.exists(journal)
    with open(journal, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if nouveau:
            w.writerow(["date", "prompt_version", "modele", "n_clauses", "n_exemples", "selection",
                        "precision", "rappel", "f1", "exact", "faux_positifs", "faux_negatifs"])
        fp = sum(h < 2 and l >= 2 for h, l in toutes)
        fn = sum(h >= 2 and l < 2 for h, l in toutes)
        r3 = lambda x: "" if x is None else round(x, 3)
        w.writerow([time.strftime("%Y-%m-%d %H:%M"), PROMPT_VERSION, "baseline_lexicale" if dry_run else MODELE,
                    len(pool), n_exemples, mode, r3(m["precision"]), r3(m["rappel"]), r3(m["f1"]),
                    r3(m["exact"]), fp, fn])
    print(f"\nRésultat ajouté à {journal} (tableau version par version pour le rapport).")
    print("Avec ~30 clauses, ces chiffres sont indicatifs : un écart de quelques points n'est pas significatif.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clauses", nargs="?", help="fichier JSON de clauses à noter")
    ap.add_argument("--exemples", help="exemples.json produit par kappa.py --consolider (jamais le lot test)")
    ap.add_argument("--echantillon", default="annotation/echantillon.json",
                    help="sert à vérifier qu'aucun exemple ne vient du lot test")
    ap.add_argument("--n-exemples", type=int, default=12, help="nombre d'exemples dans le prompt (10 à 15)")
    ap.add_argument("--selection", choices=["diversifie", "similaire"], default="diversifie")
    ap.add_argument("--dev", metavar="EXEMPLES_JSON",
                    help="mesure le prompt en leave-one-out sur exemples.json (pas besoin de 'clauses')")
    ap.add_argument("--dry-run", action="store_true", help="sans appel API (baseline lexicale)")
    ap.add_argument("--tout-envoyer", action="store_true", help="ignore le pré-filtre lexical")
    ap.add_argument("--sortie", default="evaluations.json")
    args = ap.parse_args()

    client = None
    if not args.dry_run:
        from groq import Groq
        from dotenv import load_dotenv
        load_dotenv()
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    if args.dev:
        pool = charger_exemples(args.dev, args.echantillon)
        evaluer_dev(pool, args.n_exemples, args.selection, client, args.dry_run)
        return
    if not args.clauses:
        ap.error("donner un fichier de clauses, ou --dev exemples.json")

    with open(args.clauses, encoding="utf-8") as f:
        clauses = json.load(f)
    pool = charger_exemples(args.exemples, args.echantillon) if args.exemples else []
    systeme_fixe = construire_prompt_systeme(choisir_exemples(pool, args.n_exemples) if pool else None)
    if pool:
        print(f"Prompt système : {len(systeme_fixe)} caractères (~{len(systeme_fixe) // 4} tokens), "
              f"{min(args.n_exemples, len(pool))} exemples, sélection {args.selection}")

    lignes, evals_par_clause = [], {}
    for cl in clauses:
        filt = filtre_lexical(cl["texte"])
        if not (filt["a_envoyer_llm"] or args.tout_envoyer):
            continue
        if pool and args.selection == "similaire":
            systeme = construire_prompt_systeme(choisir_exemples(pool, args.n_exemples, "similaire", cl))
        else:
            systeme = systeme_fixe
        evals = simuler_evals(cl) if args.dry_run else evaluer_clause(client, cl, systeme)
        evals_par_clause[cl["id"]] = evals
        for e in evals:
            lignes.append({"id_clause": cl["id"], **e,
                           "score": round(CATEGORIES[e["categorie"]]["poids"] * e["niveau"] / 3, 3),
                           "modele": "baseline_lexicale" if args.dry_run else MODELE,
                           "prompt_version": PROMPT_VERSION})
        print(ligne_resultat(cl["id"], evals, filt))

    with open(args.sortie, "w", encoding="utf-8") as f:
        json.dump(lignes, f, ensure_ascii=False, indent=2)

    print("\nScore document :")
    print(json.dumps(score_document(evals_par_clause, len(clauses)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
