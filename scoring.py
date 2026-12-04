"""
ETICS - Scoring de production des clauses par LLM (4 threads / 4 clés API Groq)
et calcul du score de toxicité par document.
"""
import os
import re
import json
import time
import hashlib
import itertools
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import oracledb
from groq import Groq
from dotenv import load_dotenv
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, confusion_matrix

# ======================================================================================
# CONFIGURATION
# ======================================================================================
FICHIER_SORTIE = "evaluations.json"
MAX_WORKERS = 4

IDS_EXEMPLES_PROMPT = {1670, 6999, 3030}

PROMPT_VERSION = "v5"
MODELE = "openai/gpt-oss-120b"
CACHE_DIR = ".cache_scoring"
CACHE_ONLY = False

oracledb.defaults.fetch_lobs = False
PRINT_LOCK = threading.Lock()
CACHE_LOCK = threading.Lock()
THREAD_LOCAL = threading.local()

CATEGORIES = {
    "equilibre_parties":     {"poids": 0.8, "def": "Déséquilibre significatif entre droits et obligations : la banque peut agir unilatéralement (modifier, suspendre, résilier, refuser sans motif ni préavis) alors que le client n'a pas de droit équivalent."},
    "transparence":          {"poids": 0.5, "def": "Clause floue, technique, ambiguë, ou qui renvoie à un document/tarif non fourni ; le client ne peut pas comprendre ce à quoi il s'engage."},
    "justice_equite":        {"poids": 0.7, "def": "Clause excessivement favorable au professionnel : exonération large de responsabilité, acceptation tacite abusive, délais de contestation anormalement courts, pénalités disproportionnées."},
    "personnes_vulnerables": {"poids": 1.0, "def": "Clause pouvant désavantager spécifiquement une personne âgée, mineure, en difficulté financière ou peu instruite (frais en cascade, procédures complexes, exclusion numérique sans alternative)."},
    "donnees_personnelles":  {"poids": 0.8, "def": "Collecte, usage, partage, transfert hors UE ou profilage de données personnelles peu encadré, finalités vagues, absence d'information sur les droits RGPD."},
    "discrimination":        {"poids": 1.0, "def": "Traitement différencié de catégories de personnes sans justification suffisante (ex. décision automatisée sans recours humain, critères opaques d'accès à un service)."},
}


# --------------------------------------------------------------------------------------
# 0. Gestion des clés API Groq (1 par thread + bascule immédiate en cas de rate limit)
# --------------------------------------------------------------------------------------
def charger_clients_groq():
    """Charge GROQ_API_KEY_1..4 (ou GROQ_API_KEY en fallback) et crée les clients Groq."""
    if CACHE_ONLY:
        print("Mode CACHE_ONLY actif : aucun appel API Groq ne sera effectué.")
        return [None]
    cles = [v.strip() for k, v in sorted(os.environ.items()) if k.startswith("GROQ_API_KEY_") and v.strip()]
    if not cles and os.getenv("GROQ_API_KEY"):
        cles = [os.getenv("GROQ_API_KEY").strip()]
    if not cles:
        raise RuntimeError("Aucune clé API trouvée dans .env (attendu : GROQ_API_KEY_1..4 ou GROQ_API_KEY).")
    print(f"Clés API Groq chargées : {len(cles)}")
    return [Groq(api_key=k) for k in cles]


def initialiser_worker(clients_pool, compteur_thread):
    """Assigne un client Groq dédié à chaque thread du ThreadPoolExecutor."""
    idx = next(compteur_thread) % len(clients_pool)
    THREAD_LOCAL.clients = clients_pool
    THREAD_LOCAL.client_idx = idx


def obtenir_client_thread(clients_fallback=None):
    """Retourne le client Groq du thread courant."""
    if hasattr(THREAD_LOCAL, "clients"):
        return THREAD_LOCAL.clients[THREAD_LOCAL.client_idx]
    if clients_fallback:
        return clients_fallback[0]
    raise RuntimeError("Client Groq non initialisé.")


def basculer_client_thread():
    """Passe à la clé API suivante sur le thread courant en cas de saturation (429)."""
    if hasattr(THREAD_LOCAL, "clients") and len(THREAD_LOCAL.clients) > 1:
        THREAD_LOCAL.client_idx = (THREAD_LOCAL.client_idx + 1) % len(THREAD_LOCAL.clients)


# --------------------------------------------------------------------------------------
# 1. Connexion & Requêtes Oracle
# --------------------------------------------------------------------------------------
def connecter_oracle():
    return oracledb.connect(user="test", password="MDP123456", dsn="localhost/XEPDB1")


def recuperer_documents(conn):
    """Récupère tous les documents ayant au moins une clause dans la table CLAUSE."""
    sql = """
        SELECT d.id_doc, d.titre, d.type_contrat, d.version, o.nom AS organisation
        FROM documents d
        JOIN organisation o ON d.id_org = o.id_org
        WHERE EXISTS (SELECT 1 FROM clause c WHERE c.id_doc = d.id_doc)
        ORDER BY d.id_doc
    """
    with conn.cursor() as cur:
        cur.execute(sql)
        return [
            {"id_doc": r[0], "titre": r[1], "type_contrat": r[2], "version": r[3], "organisation": r[4]}
            for r in cur
        ]


def recuperer_clauses_doc(conn, id_doc, type_contrat):
    sql = """
        SELECT id_clause, ordre, article, titre, texte
        FROM clause
        WHERE id_doc = :id_doc
        ORDER BY ordre
    """
    with conn.cursor() as cur:
        cur.execute(sql, {"id_doc": id_doc})
        return [
            {"id": r[0], "ordre": r[1], "article": r[2], "titre": r[3], "texte": r[4], "type_contrat": type_contrat}
            for r in cur
        ]

ENTETES_REPETES = {
    "CONVENTION DE COMPTE PARTICULIERS CONDITIONS GÉNÉRALES",
    "CONDITIONS GÉNÉRALES",
    "SOMMAIRE",
    "TABLE DES MATIÈRES",
}

TITRES_INVALIDES = {
    "ci-après", "ci-apres", "et", "ou", "le", "la", "les",
    "de", "des", "du", "au", "aux", "en", "par", "pour", "sur", "dans",
}

RE_BANDEAU_PAGE = re.compile(
    r"Réf\.\s*:.*?(?:\d+\s*/\s*\d+|en vigueur au \d{2}/\d{2}/\d{4})",
    flags=re.DOTALL,
)

def texte_utile_sans_bandeau(clause):
    """Retire les bandeaux de pagination uniquement pour mesurer le vrai contenu textuel."""
    complet = texte_complet_clause(clause)
    sans_bandeau = RE_BANDEAU_PAGE.sub(" ", complet)
    return re.sub(r"\s+", " ", sans_bandeau).strip()


def est_bruit_extraction(clause):
    """Détecte uniquement les vrais artefacts (en-têtes seuls, sommaires, fragments vides)."""
    titre = (clause.get("titre") or "").strip()
    texte = (clause.get("texte") or "").strip()
    titre_norm = re.sub(r"\s+", " ", titre).strip(" :.-").upper()
    texte_norm = re.sub(r"\s+", " ", texte).strip()
    utile = texte_utile_sans_bandeau(clause)

    # 1. En-têtes répétés ou pagination isolée (uniquement s'il n'y a pas de vrai texte derrière)
    if titre_norm in ENTETES_REPETES and len(texte_norm) < 40:
        return True
    if re.match(r"^/\s*\d+$", titre) and len(utile) < 40:
        return True

    # 2. Titres orphelins / mots-outils isolés sans corps de texte valide
    if titre and len(texte_norm) < 40:
        titre_clean = titre.lower().strip(" :.")
        if titre_clean in TITRES_INVALIDES:
            return True
        if titre[0].islower() and len(titre.split()) <= 2:
            return True

    # 3. Entrées de sommaire (points de suite ou lignes terminées par un numéro de page)
    if re.search(r"\.{4,}|(\.\s){4,}", texte_norm):
        return True
    lignes = [l.strip() for l in texte.splitlines() if l.strip()]
    if len(lignes) >= 3:
        lignes_avec_num_page = sum(1 for l in lignes if re.search(r"\b\d{1,3}$", l))
        if lignes_avec_num_page / len(lignes) >= 0.7:
            return True

    return False


def est_clause_valide(clause):
    """Filtre les exemples du prompt et les artefacts PDF en évaluant TITRE + TEXTE."""
    if clause["id"] in IDS_EXEMPLES_PROMPT:
        return False
    if est_bruit_extraction(clause):
        return False
    utile = texte_utile_sans_bandeau(clause)
    if len(utile) < 40 or sum(c.isalpha() for c in utile) < 25:
        return False
    return True

def recuperer_golden_dataset(conn):
    """Récupère les clauses annotées par des humains depuis Oracle (hors exemples du prompt)."""
    sql = """
        WITH agg AS (
            SELECT a.id_clause, ct.libelle, FLOOR(MEDIAN(a.niveau))AS niveau_humain
            FROM annotation a
            JOIN categorie_toxicite ct ON a.id_cat = ct.id_cat
            GROUP BY a.id_clause, ct.libelle
        )
        SELECT c.id_clause, c.titre, d.type_contrat, c.texte, agg.libelle, agg.niveau_humain
        FROM agg
        JOIN clause c ON agg.id_clause = c.id_clause
        JOIN documents d ON c.id_doc = d.id_doc
    """
    dataset = {}
    with conn.cursor() as cur:
        cur.execute(sql)
        for id_clause, titre, type_contrat, texte, libelle, niveau_humain in cur:
            if id_clause in IDS_EXEMPLES_PROMPT:
                continue
            if id_clause not in dataset:
                dataset[id_clause] = {
                    "id": id_clause,
                    "titre": titre,
                    "type_contrat": type_contrat,
                    "texte": texte,
                    "attendu": {cat: 0 for cat in CATEGORIES},
                }
            dataset[id_clause]["attendu"][libelle] = int(niveau_humain)
    return list(dataset.values())


# --------------------------------------------------------------------------------------
# 2. Construction du texte complet (titre + texte) et Prompts
# --------------------------------------------------------------------------------------
def texte_complet_clause(clause):
    """Concatène proprement le titre et le texte de la clause pour l'évaluation et la vérification d'extrait."""
    titre = (clause.get("titre") or "").strip()
    texte = (clause.get("texte") or "").strip()
    if titre and texte and titre.lower() not in texte[:len(titre) + 15].lower():
        return f"{titre}\n{texte}"
    return texte or titre


def construire_prompt_systeme():
    defs = "\n".join(f"- {k} : {v['def']}" for k, v in CATEGORIES.items())
    return f"""Tu es un expert en droit de la consommation et en éthique des contrats bancaires.
Tu évalues des clauses de contrats bancaires français (conventions de compte, contrats carte, prêts)
du point de vue d'un client particulier, selon 6 critères éthiques.

LANGUE OBLIGATOIRE : Rédige TOUTES les justifications EXCLUSIVEMENT en français. Ne réponds jamais en anglais.

IMPORTANT : une clause peut être légale et pourtant éthiquement problématique (déséquilibre contractuel,
manque de transparence). En revanche, NE SANCTIONNE PAS le fonctionnement normal d'un service bancaire ni
les rappels d'obligations légales d'ordre public qui protègent le client ou encadrent les paiements.

Catégories :
{defs}

Échelle de niveau, pour chaque catégorie :
0 = aucun problème (clause neutre, protectrice pour le client, fonctionnement normal ou simple rappel de la loi)
1 = léger : formulation défavorable mais encadrée (motif précisé, préavis, recours possible)
2 = modéré : vrai pouvoir unilatéral de la banque sans contrepartie ou flou réel pénalisant le client
3 = grave : clause très déséquilibrée, potentiellement abusive, ou atteinte forte (discrimination, transfert de données sans cadre)

Méthode, dans cet ordre :
A. Dis QUI bénéficie de la clause : "client", "banque" ou "neutre". Si elle donne un droit ou une
   protection au client (ex. "le client peut résilier à tout moment sans frais", ou obligation de preuve
   pesant sur la banque), tout est à 0, même si elle contient des mots comme "à tout moment" ou "sans préavis".
B. Désigne la catégorie PRINCIPALE touchée, ou "aucune".
C. Note les 6 catégories. La catégorie principale peut aller de 1 à 3. Une autre catégorie n'est
   au-dessus de 0 que si la clause la touche DIRECTEMENT et pour une autre raison ; dans le doute, 0.

Calibrage strict des niveaux :
1. La majorité des clauses d'un contrat bancaire sont à 0 ou 1. Le niveau 2 doit correspondre à un vrai
   déséquilibre ou une vraie opacité ; le niveau 3 est RARE : réserve-le à ce qu'un juriste consommateur
   signalerait sans hésiter.
2. Une clause défavorable n'est PAS problématique dans toutes les catégories à la fois. Ne recopie pas la
   même note d'une catégorie à l'autre.
3. Chaque contrepartie fait baisser le niveau d'au moins 1 : préavis, motif précis, droit de résilier
   sans frais, information du client, recours.
4. transparence > 0 seulement si la clause est réellement floue ou incompréhensible pour un non-juriste.
   Un simple renvoi standard aux Conditions Particulières ou au barème tarifaire joint au contrat = 0 ou 1 max, jamais 2.
5. personnes_vulnerables > 0 seulement si la clause touche PLUS DUREMENT une personne fragile (frais
   d'incident en cascade, mineurs, majeurs protégés, client en difficulté financière, exigence numérique sans alternative),
   pas parce qu'elle s'applique à tous les clients.
6. justice_equite > 0 seulement pour une exonération de responsabilité, une acceptation tacite, un délai
   de contestation anormalement court ou une pénalité. Pouvoir unilatéral de modifier, suspendre ou résilier = equilibre_parties.
7. Dispositions légales, réglementaires et fonctionnement bancaire normal : mets 0 (ou 1 au plus si la banque
   ajoute une contrainte propre) pour :
   - le rappel de la loi (Code monétaire et financier, DSP2, Code de la consommation, LCB-FT, secret bancaire,
     interdiction bancaire art. L.131-73 CMF, délai légal de contestation de 13 mois / 70 jours hors EEE art. L.133-24 CMF,
     franchise légale de 50 € avant opposition art. L.133-19 CMF, responsabilité en cas de négligence grave) ;
   - le fonctionnement technique normal d'une carte (vérifier son solde avant de payer, composition du code PIN,
     plafonds de retrait/paiement ou du sans-contact, débit immédiat du compte, solidarité des cotitulaires d'un compte joint,
     résiliation par la banque avec le préavis légal de 2 mois art. L.314-13 CMF).
8. Acceptation tacite prévue par la loi (tarifs annoncés deux mois avant, droit de résilier sans frais) :
   justice_equite = 1. Acceptation tacite ou délai de contestation fixés arbitrairement par la banque : 2 ou 3.
9. Clause mixte (une partie favorable au client, une partie favorable à la banque) : note la partie
   défavorable, en tenant compte de sa contrepartie.
10. Simple titre de section/article sans contenu normatif, ligne de grille tarifaire ou fragment technique/en-tête
    incomplet : mets 0 partout. Ne pénalise jamais un titre parce qu'il ne détaille pas les sous-articles suivants.
11. Convention pour professionnels : lis-la du point de vue d'un petit professionnel (artisan, auto-entrepreneur).

Règles STRICTES pour le champ "extrait" :
- Si niveau == 0 : "extrait" DOIT être "".
- Si niveau > 0 : "extrait" DOIT être une sous-chaîne COPIÉE MOT POUR MOT (caractère pour caractère)
  depuis la clause fournie (titre ou corps), d'au maximum 20 mots.
- INTERDICTION ABSOLUE d'utiliser "...", "…", des crochets "[...]" ou de paraphraser. Prends un seul
  segment continu tel quel dans le texte.

Sortie :
- "justification" = 1 phrase courte EN FRANÇAIS pour un niveau > 0, "" pour un niveau 0.
- Réponds uniquement en JSON, sans texte autour, dans ce format :
{{
  "beneficiaire": "client | banque | neutre",
  "categorie_principale": "<une des 6 catégories ou aucune>",
  "evaluations": [
    {{"categorie": "<une des 6 catégories>", "niveau": 0, "justification": "", "extrait": ""}}
  ]
}}
Les 6 catégories doivent toutes apparaître, dans l'ordre : {", ".join(CATEGORIES)}.

Exemples notés par des humains :

[1] "Crédits immobiliers et crédits d’investissement divers — ■Taux d’intérêt Nous consulter ■Assurance Emprunteur(2) Les cotisations d’assurance sont établies en fonction de l’âge et de l’état de santé de l’emprunteur à l’adhésion, du type de projet et du mode de remboursement (prêt amortissable ou in fine). ■Assurance Perte d’Emploi (facultative)"
→ equilibre_parties = 0 ; transparence = 1 ; justice_equite = 0 ; personnes_vulnerables = 0 ; donnees_personnelles = 1 ; discrimination = 2 
(Assurance emprunteur selon l'âge et l'état de santé ; taux « nous consulter ».)

[2] "Formalités d’identification — L’ouverture d’un compte courant dans les livres de La Banque ne peut avoir lieu qu’après l’accomplissement des formalités d’identification et de dépôt des spécimens de signature telles qu’énoncées ci-après. Le Client doit par conséquent produire les documents suivants : - une copie de la carte d’identité nationale, ainsi que des personnes mandatées pour faire fonctionner le compte courant. - Un justificatif de domicile datant de moins de trois mois. - En cas d’hébergement le client doit fournir une attestation manuscrite et signée du logeur accompagnée d’une copie pièce identité et le justificatif de domicile de ce dernier. -Des documents ou précisions complémentaires sont susceptibles d’être demandés, notamment pour les comptes ouverts aux personnes résidant à l’étranger. La Banque déclare l'ouverture du compte à l'administration fiscale conformément aux dispositions légales en vigueur."
→ equilibre_parties = 0 ; transparence = 0 ; justice_equite = 0 ; personnes_vulnerables = 1 ; donnees_personnelles = 0 ; discrimination = 0 
(Justificatifs stricts, charge particulière pour les personnes hébergées.)

[3] "Il n’est pas accusé réception à l’occasion de l’envoi annuel du formulaire postérieurement à la conclusion du contrat ou de la convention. BNP Paribas, SA au capital 2 499 597 122 € - siège social : 16 boulevard des Italiens 75009 PARIS, immatriculée sous le Nº 662 042 449 RCS Paris. - ORIAS nº 07 022 735, www.orias.fr – Studio BDDF - Réf. PV24207-1 - Avril 2019. Ce document est imprimé sur du papier certifié. Convention de Compte - Services Bancaires de Base - Édition Avril 2019 PV24207-1"
→ equilibre_parties = 0 ; transparence = 0 ; justice_equite = 0 ; personnes_vulnerables = 0 ; donnees_personnelles = 0 ; discrimination = 0 
(Mentions légales sans enjeu.)
"""


def construire_prompt_utilisateur(clause):
    ctx = ""
    if clause.get("type_contrat"):
        ctx += f"Type de document : {clause['type_contrat']}\n"
    if clause.get("titre"):
        ctx += f"Titre de l'article : {clause['titre']}\n"
    return f"{ctx}Clause à évaluer :\n\"\"\"\n{clause['texte']}\n\"\"\""


# --------------------------------------------------------------------------------------
# 3. Appel LLM avec cache SHA-256 (thread-safe)
# --------------------------------------------------------------------------------------
def cle_cache(texte_complet, systeme):
    return hashlib.sha256(f"{MODELE}|{PROMPT_VERSION}|{systeme}|{texte_complet}".encode()).hexdigest()


def chemin_cache(texte_complet, systeme):
    return os.path.join(CACHE_DIR, cle_cache(texte_complet, systeme) + ".json")


def normaliser_pour_recherche(s):
    """Normalise espaces, apostrophes typographiques et tirets insécables pour vérifier l'extrait."""
    s = (s or "").replace("’", "'").replace("‘", "'").replace("‑", "-").replace("–", "-")
    return " ".join(s.split()).lower()


def extraire_json_propre(contenu):
    """Nettoie d'éventuelles balises markdown avant parsing JSON."""
    if not contenu:
        raise ValueError("Réponse vide du modèle.")
    txt = contenu.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.DOTALL).strip()
    return json.loads(txt)


def valider(rep, texte_complet):
    evals = {e["categorie"]: e for e in rep.get("evaluations", []) if e.get("categorie") in CATEGORIES}
    if len(evals) != len(CATEGORIES):
        raise ValueError(f"catégories manquantes : {set(CATEGORIES) - set(evals)}")
    norm = normaliser_pour_recherche(texte_complet)
    sortie = []
    for cat in CATEGORIES:
        e = evals[cat]
        niveau = int(e["niveau"])
        if not 0 <= niveau <= 3:
            raise ValueError(f"niveau hors échelle : {niveau}")
        extrait = (e.get("extrait") or "").strip()
        if niveau == 0:
            extrait = ""
            extrait_ok = True
        else:
            extrait_ok = bool(extrait) and (normaliser_pour_recherche(extrait) in norm)
        sortie.append({
            "categorie": cat,
            "niveau": niveau,
            "score": round(CATEGORIES[cat]["poids"] * niveau / 3, 3),
            "justification": (e.get("justification") or "").strip() if niveau > 0 else "",
            "extrait": extrait,
            "extrait_verifie": extrait_ok,
        })
    return sortie


META = {}


def evaluer_clause(clause, systeme, clients_fallback=None, max_essais=8):
    os.makedirs(CACHE_DIR, exist_ok=True)
    texte_complet = texte_complet_clause(clause)
    chemin = chemin_cache(texte_complet, systeme)

    if os.path.exists(chemin):
        with CACHE_LOCK:
            with open(chemin, encoding="utf-8") as f:
                cache = json.load(f)
            META[clause["id"]] = cache["meta"]
        return cache["evaluations"]
    if CACHE_ONLY:
        raise RuntimeError(f"Cache manquant pour la clause {clause['id']} (appel API bloqué par CACHE_ONLY=True).")
    derniere_erreur = None
    for essai in range(max_essais):
        client = obtenir_client_thread(clients_fallback)
        try:
            r = client.chat.completions.create(
                model=MODELE,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": systeme},
                    {"role": "user", "content": construire_prompt_utilisateur(clause)},
                ],
            )
            brut = extraire_json_propre(r.choices[0].message.content)
            res = valider(brut, texte_complet)
            meta = {
                "beneficiaire": brut.get("beneficiaire", "?"),
                "categorie_principale": brut.get("categorie_principale", "?"),
            }
            with CACHE_LOCK:
                META[clause["id"]] = meta
                tmp_cache = chemin + f".{threading.get_ident()}.tmp"
                with open(tmp_cache, "w", encoding="utf-8") as f:
                    json.dump({"evaluations": res, "meta": meta}, f, ensure_ascii=False)
                os.replace(tmp_cache, chemin)
            return res
        except Exception as e:
            derniere_erreur = e
            basculer_client_thread()
            est_rate_limit = "429" in str(e) or "rate_limit" in str(e).lower()
            attente = 0.5 if (est_rate_limit and essai == 0) else min(30.0, (2 ** essai) * 1.2)
            with PRINT_LOCK:
                print(f"    [!] Erreur/limite API sur clause {clause['id']} (essai {essai + 1}/{max_essais}), pause {attente:.1f}s : {e}")
            time.sleep(attente)
    raise RuntimeError(f"Échec définitif clause {clause['id']} après {max_essais} essais : {derniere_erreur}")


# --------------------------------------------------------------------------------------
# 4. Calcul du score de toxicité par clause et par document
# --------------------------------------------------------------------------------------
POIDS_TOTAL = sum(c["poids"] for c in CATEGORIES.values())
SEUIL_TOXIQUE = 45
DENSITE_MAX = 0.45  # 45% de clauses problématiques pour saturer la densité
CATS_GRAVES = {"discrimination", "personnes_vulnerables"}
METHODE_SCORING = f"0.4 * densite(sat.{int(DENSITE_MAX * 100)}%) + 0.4 * gravite_top10% + 0.2 * moyenne (seuil={SEUIL_TOXIQUE}, veto=niv3)"

def score_clause(evals):
    """Moyenne pondérée normalisée entre 0 et 1."""
    return sum(CATEGORIES[e["categorie"]]["poids"] * e["niveau"] / 3 for e in evals) / POIDS_TOTAL


def score_document(evals_par_clause, nb_clauses_total):
    if nb_clauses_total == 0:
        return {"score": 0.0, "toxique": False, "methode": METHODE_SCORING, "detail": {}}

    niveaux_max = {cid: max(e["niveau"] for e in ev) for cid, ev in evals_par_clause.items()}
    scores_pond = {cid: score_clause(ev) for cid, ev in evals_par_clause.items()}

    problematiques = [cid for cid, m in niveaux_max.items() if m >= 2]
    densite_brute = len(problematiques) / nb_clauses_total
    densite = min(1.0, densite_brute / DENSITE_MAX)

    # Gravité : moyenne des scores pondérés sur le pire décile (au moins 5 clauses)
    k = max(5, round(0.10 * nb_clauses_total))
    top_scores = sorted(scores_pond.values(), reverse=True)[:k]
    gravite = (sum(top_scores) / len(top_scores)) if top_scores else 0.0

    # Moyenne globale pondérée sur tout le contrat pour éviter les effets de seuil
    moyenne_globale = sum(scores_pond.values()) / nb_clauses_total

    score = round(100 * (0.4 * densite + 0.4 * gravite + 0.2 * moyenne_globale), 1)

    veto = [
        cid for cid, ev in evals_par_clause.items()
        for e in ev if e["categorie"] in CATS_GRAVES and e["niveau"] == 3
    ]
    par_categorie = {
        c: sum(1 for ev in evals_par_clause.values() for e in ev if e["categorie"] == c and e["niveau"] >= 2)
        for c in CATEGORIES
    }

    return {
        "score": score,
        "toxique": score >= SEUIL_TOXIQUE or bool(veto),
        "methode": METHODE_SCORING,
        "detail": {
            "nb_clauses_total": nb_clauses_total,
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
# 5. Évaluation R&D avec scikit-learn (vs table annotation)
# --------------------------------------------------------------------------------------
def evaluer_performance_llm(golden_clauses, systeme, clients_pool):
    """Compare les notes du LLM aux annotations humaines avec sklearn.metrics."""
    if not golden_clauses:
        print("\nAucune clause annotée trouvée dans la table annotation.")
        return

    y_true_par_cat = defaultdict(list)
    y_pred_par_cat = defaultdict(list)

    for cl in golden_clauses:
        evals = evaluer_clause(cl, systeme, clients_fallback=clients_pool)
        pred = {e["categorie"]: e["niveau"] for e in evals}
        for cat in CATEGORIES:
            y_true_par_cat[cat].append(cl["attendu"][cat])
            y_pred_par_cat[cat].append(pred[cat])

    print(f"\n=== ÉVALUATION R&D ({len(golden_clauses)} clauses golden | prompt {PROMPT_VERSION}) ===")
    print(f"{'Catégorie':<22} {'Pos.':>4} {'Préc.':>6} {'Rappel':>6} {'F1':>6} {'Exact':>6}")

    y_true_all, y_pred_all = [], []
    for cat in CATEGORIES:
        yt, yp = y_true_par_cat[cat], y_pred_par_cat[cat]
        y_true_all.extend(yt)
        y_pred_all.extend(yp)

        yt_bin = [int(v >= 2) for v in yt]
        yp_bin = [int(v >= 2) for v in yp]

        p = precision_score(yt_bin, yp_bin, zero_division=0)
        r = recall_score(yt_bin, yp_bin, zero_division=0)
        f1 = f1_score(yt_bin, yp_bin, zero_division=0)
        acc = accuracy_score(yt, yp)
        print(f"{cat:<22} {sum(yt_bin):>4} {p:>6.2f} {r:>6.2f} {f1:>6.2f} {acc:>6.2f}")

    yt_all_bin = [int(v >= 2) for v in y_true_all]
    yp_all_bin = [int(v >= 2) for v in y_pred_all]
    print("-" * 55)
    print(
        f"{'GLOBAL':<22} {sum(yt_all_bin):>4} "
        f"{precision_score(yt_all_bin, yp_all_bin, zero_division=0):>6.2f} "
        f"{recall_score(yt_all_bin, yp_all_bin, zero_division=0):>6.2f} "
        f"{f1_score(yt_all_bin, yp_all_bin, zero_division=0):>6.2f} "
        f"{accuracy_score(y_true_all, y_pred_all):>6.2f}"
    )

    print("\nMatrice de confusion 4x4 (lignes = humain 0-3, colonnes = LLM 0-3) :")
    mat = confusion_matrix(y_true_all, y_pred_all, labels=[0, 1, 2, 3])
    for i, ligne in enumerate(mat):
        print(f"  {i} | " + " ".join(f"{val:>4}" for val in ligne))


def sauvegarder_json(resultats_globaux):
    """Écrit de manière atomique l'état courant des résultats dans FICHIER_SORTIE."""
    tmp_fichier = FICHIER_SORTIE + ".tmp"
    with open(tmp_fichier, "w", encoding="utf-8") as f:
        json.dump({
            "modele": MODELE,
            "prompt_version": PROMPT_VERSION,
            "nb_documents_traites": len(resultats_globaux),
            "documents": resultats_globaux,
        }, f, ensure_ascii=False, indent=2)
    os.replace(tmp_fichier, FICHIER_SORTIE)


# --------------------------------------------------------------------------------------
# 6. Exécution principale (chargement Oracle upfront + pool multi-clés Groq)
# --------------------------------------------------------------------------------------
def main():
    t_debut = time.time()
    load_dotenv()
    clients_pool = charger_clients_groq()
    nb_workers = min(MAX_WORKERS, len(clients_pool))

    conn = connecter_oracle()
    try:
        golden_clauses = recuperer_golden_dataset(conn)
        documents = recuperer_documents(conn)
        corpus_a_traiter = []
        total_ignores = 0
        for doc in documents:
            clauses = recuperer_clauses_doc(conn, doc["id_doc"], doc["type_contrat"])
            clauses_valides = []
            ids_ignores = []

            for cl in clauses:
                if est_clause_valide(cl):
                    clauses_valides.append(cl)
                else:
                    ids_ignores.append(cl["id"])
                    total_ignores += 1
            if clauses_valides:
                corpus_a_traiter.append((doc, clauses_valides))
        print(f"[Nombre de clause ignorés  : {total_ignores} blocs ignorés")
    finally:
        conn.close()

    nb_docs_total = len(corpus_a_traiter)
    nb_clauses_totales = sum(len(cls) for _, cls in corpus_a_traiter)
    print(
        f"Documents à traiter : {nb_docs_total} | "
        f"Clauses valides totales : {nb_clauses_totales} | "
        f"Workers actifs : {nb_workers}"
    )

    systeme_fixe = construire_prompt_systeme()
    clauses_traitees_global = 0
    nb_extraits_total = 0
    nb_extraits_verifies = 0
    resultats_globaux = []
    compteur_thread = itertools.count()

    with ThreadPoolExecutor(
        max_workers=nb_workers,
        initializer=initialiser_worker,
        initargs=(clients_pool, compteur_thread),
    ) as executor:
        for idx_doc, (doc, clauses_a_evaluer) in enumerate(corpus_a_traiter, 1):
            nb_clauses_doc = len(clauses_a_evaluer)
            print(f"\n--- [Doc {idx_doc}/{nb_docs_total}] ID={doc['id_doc']} | {doc['titre']} ({nb_clauses_doc} clauses) ---")

            deja_en_cache = {
                cl["id"]: os.path.exists(chemin_cache(texte_complet_clause(cl), systeme_fixe))
                for cl in clauses_a_evaluer
            }

            futures = {
                executor.submit(evaluer_clause, cl, systeme_fixe): cl
                for cl in clauses_a_evaluer
            }

            resultats_par_id = {}
            for idx_cl, future in enumerate(as_completed(futures), 1):
                cl = futures[future]
                evals = future.result()
                resultats_par_id[cl["id"]] = evals
                clauses_traitees_global += 1
                # source = "CACHE" if deja_en_cache[cl["id"]] else "API"

                # with PRINT_LOCK:
                #     print(
                #         f"  Clause {idx_cl}/{nb_clauses_doc} "
                #         f"(Total : {clauses_traitees_global}/{nb_clauses_totales}) "
                #         f"[{source}] ID={cl['id']}"
                #     )

            evals_par_clause = {}
            clauses_sortie = []
            for cl in clauses_a_evaluer:
                evals = resultats_par_id[cl["id"]]
                evals_par_clause[cl["id"]] = evals
                for e in evals:
                    if e["niveau"] > 0:
                        nb_extraits_total += 1
                        if e["extrait_verifie"]:
                            nb_extraits_verifies += 1
                clauses_sortie.append({
                    "id_clause": cl["id"],
                    "article": cl["article"],
                    "titre": cl["titre"],
                    "score_global_clause": round(score_clause(evals), 3),
                    "evaluations": evals,
                })

            doc_score = score_document(evals_par_clause, nb_clauses_doc)
            print(
                f"=> [Doc {doc['id_doc']}] {doc['titre']} ({doc['organisation']}) "
                f"-> Score: {doc_score['score']}/100 | Toxique: {doc_score['toxique']}"
            )

            resultats_globaux.append({
                "document": doc,
                "score_document": doc_score,
                "clauses": clauses_sortie,
            })

            sauvegarder_json(resultats_globaux)
            print(f"   [Sauvegarde OK -> {FICHIER_SORTIE} ({len(resultats_globaux)}/{nb_docs_total} docs)]")

    nb_toxiques = sum(1 for r in resultats_globaux if r["score_document"]["toxique"])

    print("\n======================================================")
    print(f"Documents traités : {len(resultats_globaux)} | Toxiques : {nb_toxiques}")
    evaluer_performance_llm(golden_clauses, systeme_fixe, clients_pool)
    print("======================================================")


if __name__ == "__main__":
    main()