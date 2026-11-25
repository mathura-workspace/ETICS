import re
import os
import json
import time
from datetime import datetime
from collections import Counter
from pathlib import Path

import fitz  # PyMuPDF
from groq import Groq, RateLimitError
from dotenv import load_dotenv

MOIS = (r"(janvier|février|fevrier|mars|avril|mai|juin|juillet|août|aout|"
        r"septembre|octobre|novembre|décembre|decembre)")

# \d{1,2} : élimine déjà 08.02.2018 (2018 = 4 chiffres)
PATTERN_ARTICLE = re.compile(
    r"^\s*(?:Article\s+)?(\d{1,2}(?:\.\d{1,2}){0,3})[\.\)\-–]?\s+(\S.{2,120})$",
    re.IGNORECASE,
)

MIN_CLAUSES = 3        # en dessous : on considère que la couche a échoué
MAX_CHARS = 8000       # une "clause" plus longue : on considère que la couche a échoué
TAILLE_CHUNK = 1500    # taille cible pour la couche 3
MIN_PREAMBULE = 200    # texte avant le 1er article gardé comme "Préambule" s'il est assez long

NOM_ORG_DEFAUT = "BANQUE SANS NOM"

NB_PAGES_ORGA = 3      # nombre de premières clauses envoyées au LLM pour la table organisation
MAX_CHARS_LLM = 6000   # garde-fou : taille max du texte envoyé au LLM

MAX_ESSAIS = 5         # nombre de tentatives sur erreur 429
PAUSE_ENTRE_APPELS = 8  # secondes de pause après chaque appel LLM (lisse le TPM)

TYPES_CONTRAT = ("convention_compte", "contrat_carte", "grille_tarifaire",
                 "banque_a_distance", "contrat_pret", "autre")  # = CHECK de la table documents

THEMES = ("definitions_objet", "ouverture_fonctionnement_compte", "moyens_paiement",
          "tarification_frais", "securite_responsabilite", "modification_contrat",
          "resiliation_cloture", "donnees_personnelles", "reclamation_mediation", "autre")
MAX_CLAUSES_LLM = 60   # nombre max de clauses dans le plan envoyé au LLM (au-delà : thème NULL)

DOSSIER_PDFS = Path("./pdfs")
DOSSIER_CACHE = Path("./cache_llm")


# ---------------------------------------------------------------- lecture
def lire_lignes(pdf_path):
    """Retourne (lignes, nb_pages). Une ligne = {page, texte, taille, gras}."""
    doc = fitz.open(pdf_path)
    nb_pages = len(doc)
    lignes = []
    for n, page in enumerate(doc, 1):
        for bloc in page.get_text("dict")["blocks"]:
            for l in bloc.get("lines", []):
                spans = l["spans"]
                txt = "".join(s["text"] for s in spans).strip()
                if not txt:
                    continue
                lignes.append({
                    "page": n,
                    "texte": txt,
                    "taille": round(spans[0]["size"], 1),
                    "gras": bool(spans[0]["flags"] & 16),
                })
    doc.close()
    return lignes, nb_pages


# ---------------------------------------------------------------- couche 1 : numérotation
def _cle(num):
    return tuple(int(x) for x in num.split("."))


# Titres de grande section (en MAJUSCULES, sensible à la casse) après lesquels la numérotation
# peut légitimement repartir de 1 : "PARTIE II ...", "ANNEXE : ...", "DISPOSITIONS SPÉCIFIQUES ..."
PATTERN_RUPTURE = re.compile(r"^\s*(PARTIE|ANNEXE|DISPOSITIONS)\b")


def nettoyer_titre(titre):
    """Retire la ponctuation parasite en début de titre : ': DEMARCHAGE' -> 'DEMARCHAGE'."""
    return re.sub(r"^[\s:;\.\)\-–—]+", "", titre).strip()


def _filtrer_sequence(cands):
    """Garde les candidats dont la numérotation suit l'ordre (1, 1.1, 2, ...)."""
    gardes, prev = [], None
    for c in cands:
        if c.get("rupture"):    # nouvelle PARTIE / ANNEXE : la numérotation peut repartir de 1
            prev = None
            continue
        k = _cle(c["article"])
        if prev is None:
            if k[0] > 1:        # le premier article doit être 0 ou 1
                continue
        elif not (k > prev and k[0] - prev[0] <= 1):
            continue            # recul ou saut > 1 : date, montant, etc.
        gardes.append(c)
        prev = k
    return gardes


def titres_numerotes(lignes):
    cands = []
    for i, l in enumerate(lignes):
        if PATTERN_RUPTURE.match(l["texte"]):
            cands.append({"idx": i, "rupture": True})
            continue
        m = PATTERN_ARTICLE.match(l["texte"])
        if not m:
            continue
        titre = nettoyer_titre(m.group(2))
        if not titre:
            continue
        if re.match(rf"^{MOIS}\b", titre, re.I):   # "12.1 janvier 2018"
            continue
        if re.match(r"^\d", titre):                # "12.1 2018", "3.5 %"
            continue
        cands.append({"idx": i, "idx_fin": i, "article": m.group(1), "titre": titre})
    return _filtrer_sequence(cands)


# ---------------------------------------------------------------- couche 2 : style
def titres_style(lignes):
    if not lignes:
        return []
    corps = Counter(l["taille"] for l in lignes).most_common(1)[0][0]
    titres = []
    for i, l in enumerate(lignes):
        t = l["texte"]
        if len(t) < 3 or len(t) >= 120 or t.isdigit():
            continue
        if not (l["taille"] > corps + 0.5 or l["gras"]):
            continue
        # titre sur plusieurs lignes consécutives : on fusionne
        if titres and titres[-1]["idx_fin"] == i - 1:
            titres[-1]["titre"] += " " + t
            titres[-1]["idx_fin"] = i
            continue
        m = PATTERN_ARTICLE.match(t)
        titres.append({
            "idx": i,
            "idx_fin": i,
            "article": m.group(1) if m else None,
            "titre": (nettoyer_titre(m.group(2)) or t) if m else (nettoyer_titre(t) or t),
        })
    return titres


# ---------------------------------------------------------------- construction
def construire_clauses(lignes, titres):
    clauses = []
    if not titres:
        return clauses

    # texte avant le premier titre
    avant = lignes[: titres[0]["idx"]]
    texte_avant = "\n".join(l["texte"] for l in avant).strip()
    if len(texte_avant) > MIN_PREAMBULE:
        clauses.append({
            "article": None, "titre": "Préambule", "texte": texte_avant,
            "page_debut": avant[0]["page"], "page_fin": avant[-1]["page"],
        })

    for k, t in enumerate(titres):
        debut = t["idx_fin"] + 1
        fin = titres[k + 1]["idx"] if k + 1 < len(titres) else len(lignes)
        corps = lignes[debut:fin]
        texte = "\n".join(l["texte"] for l in corps).strip() or t["titre"]  # texte NOT NULL
        page_debut = lignes[t["idx"]]["page"]
        clauses.append({
            "article": t["article"],
            "titre": t["titre"][:255],
            "texte": texte,
            "page_debut": page_debut,
            "page_fin": corps[-1]["page"] if corps else page_debut,
        })

    for i, c in enumerate(clauses, 1):
        c["ordre"] = i
    return clauses


def _valide(clauses):
    return (len(clauses) >= MIN_CLAUSES
            and max(len(c["texte"]) for c in clauses) <= MAX_CHARS)


# ---------------------------------------------------------------- couche 3 : repli
def decouper_par_taille(lignes, taille=TAILLE_CHUNK):
    """Regroupe les lignes en blocs d'environ `taille` caractères, coupés en fin de phrase."""
    clauses, buf, longueur = [], [], 0

    def vider():
        nonlocal buf, longueur
        if buf:
            clauses.append({
                "article": None,
                "titre": None,
                "texte": "\n".join(l["texte"] for l in buf).strip(),
                "page_debut": buf[0]["page"],
                "page_fin": buf[-1]["page"],
            })
        buf, longueur = [], 0

    for l in lignes:
        buf.append(l)
        longueur += len(l["texte"]) + 1
        fin_phrase = l["texte"].endswith((".", ";", ":"))
        if (longueur >= taille and fin_phrase) or longueur >= taille * 1.5:
            vider()
    vider()

    for i, c in enumerate(clauses, 1):
        c["ordre"] = i
    return clauses


# ---------------------------------------------------------------- point d'entrée
def decouper_document(pdf_path):
    lignes, nb_pages = lire_lignes(pdf_path)
    if not lignes:  # PDF scanné / sans texte
        return {"nb_pages": nb_pages, "methode": "vide", "clauses": []}

    for nom, fonction in (("numerote", titres_numerotes), ("style", titres_style)):
        clauses = construire_clauses(lignes, fonction(lignes))
        if clauses and _valide(clauses):
            return {"nb_pages": nb_pages, "methode": nom, "clauses": clauses}

    return {"nb_pages": nb_pages, "methode": "taille",
            "clauses": decouper_par_taille(lignes)}


################################################################################
# FUSION AVEC TABLE_ORGANISATION
################################################################################

def clauses_en_texte(clauses):
    return "\n\n".join(
        f"[Article {c['article'] or '?'} - {c['titre'] or ''} - p.{c['page_debut']}]\n{c['texte']}"
        for c in clauses
    )


load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def plan_pour_llm(clauses):
    """Plan compact du document : 'ordre | article | titre (ou début du texte)', une ligne par clause."""
    lignes = []
    for c in clauses[:MAX_CLAUSES_LLM]:
        libelle = (c["titre"] or c["texte"][:80]).replace("\n", " ")
        lignes.append(f"{c['ordre']} | {c['article'] or '?'} | {libelle[:80]}")
    return "\n".join(lignes)


def analyser_avec_llm(texte, nom_fichier, plan, max_essais=MAX_ESSAIS):
    """Appel LLM avec réessai automatique en cas d'erreur 429 (rate limit)."""
    liste_themes = ", ".join(THEMES)
    prompt = f"""
    Voici le début d'un document bancaire (premières clauses).
    Nom du fichier : {nom_fichier}

    {texte}

    Voici le plan complet du document (numéro | article | titre ou début du texte) :

    {plan}

    Extrais les informations sous forme d'un objet JSON strict respectant la structure suivante :

    {{
      "organisation": {{
        "nom": "Nom de la banque",
        "secteur": "Secteur concerné par le document",
        "pays": "Pays d'émission du document"
      }},
      "document": {{
        "type_contrat": "un parmi : convention_compte, contrat_carte, grille_tarifaire, banque_a_distance, contrat_pret, autre",
        "titre": "Titre du document",
        "version": "Version ou référence du document (ex : 'v2', 'septembre 2021'), sinon null",
        "date_effet": "Date d'entrée en vigueur au format YYYY-MM-DD, sinon null",
        "langue": "Code langue ISO sur 2 lettres (ex : fr, en)"
      }},
      "themes": {{
        "<numéro de la clause>": "<thème de la clause>"
      }}
    }}

    Règles :
    - themes : une entrée par numéro du plan ci-dessus, avec comme valeur exactement l'un de ces thèmes : {liste_themes}. Utilise "autre" si aucun ne convient.
    - Si une information n'apparaît pas dans le texte, mets null.
    - type_contrat doit être exactement l'une des valeurs listées ; en cas de doute, utilise "autre".
    - date_effet : uniquement une date complète au format YYYY-MM-DD ; si seul le mois ou l'année est connu, mets null.
    - N'invente rien : base-toi uniquement sur le texte et le nom du fichier.
    """

    for essai in range(max_essais):
        try:
            response = client.chat.completions.create(
                model="openai/gpt-oss-120b",
                messages=[
                    {"role": "system", "content": "Tu es un assistant spécialisé dans l'extraction de données juridiques en JSON."},
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"},
            )
            return json.loads(response.choices[0].message.content)
        except RateLimitError:
            attente = 20 * (essai + 1)   # 20s, 40s, 60s, ...
            print(f"-- 429, nouvelle tentative dans {attente}s ({essai + 1}/{max_essais})")
            time.sleep(attente)

    raise RuntimeError("rate limit persistant après plusieurs tentatives")


# ---------------------------------------------------------------- cache LLM
def donnees_pour(chemin_pdf, texte, plan):
    """Retourne la réponse du LLM pour ce PDF, depuis le cache si elle existe."""
    DOSSIER_CACHE.mkdir(exist_ok=True)
    fichier_cache = DOSSIER_CACHE / (chemin_pdf.stem + ".json")

    if fichier_cache.exists():
        donnees = json.loads(fichier_cache.read_text(encoding="utf-8"))
        # ancien cache (avant documents / clause) : clés manquantes -> on refait l'appel
        if "document" in donnees and "themes" in donnees:
            print("-- (cache)")
            return donnees

    donnees = analyser_avec_llm(texte, chemin_pdf.name, plan)
    donnees.setdefault("themes", {})   # évite de refaire l'appel à chaque run si le LLM l'omet
    # on sauvegarde tout de suite : si ça plante plus loin, rien n'est perdu
    fichier_cache.write_text(json.dumps(donnees, ensure_ascii=False, indent=2), encoding="utf-8")
    time.sleep(PAUSE_ENTRE_APPELS)  # lisse le TPM (uniquement après un vrai appel)
    return donnees


# ---------------------------------------------------------------- SQL
# demander direct format sql -> souci avec ' -> donc on fait une clé "organisation"
# -> formater en python pour éviter les ' -> faire les insert

def formater_valeur_sql(valeur):
    """Variable python -> littéral SQL. "Caisse d'Épargne" -> 'Caisse d''Épargne'"""
    if valeur is None or str(valeur).strip() == "":
        return "NULL"
    texte_echappe = str(valeur).replace("'", "''")
    return f"'{texte_echappe}'"

def nom_organisation(donnees):
    """Nom de l'organisation, ou NOM_ORG_DEFAUT si le LLM n'a rien trouvé (null / vide)."""
    org = donnees.get("organisation") or {}
    nom = org.get("nom")
    return str(nom).strip() if nom and str(nom).strip() else NOM_ORG_DEFAUT


def generer_insert_organisation(donnees):
    org = donnees.get("organisation") or {}

    nom = formater_valeur_sql(nom_organisation(donnees))
    secteur = formater_valeur_sql(org.get("secteur"))
    pays = formater_valeur_sql(org.get("pays"))

    return (
        f"INSERT INTO ORGANISATION (NOM, SECTEUR, PAYS) "
        f"VALUES ({nom}, {secteur}, {pays});"
    )


def _date_oracle(valeur):
    """'2021-09-01' -> TO_DATE('2021-09-01', 'YYYY-MM-DD') ; date absente ou invalide -> NULL."""
    try:
        datetime.strptime(str(valeur), "%Y-%m-%d")
    except ValueError:
        return "NULL"
    return f"TO_DATE('{valeur}', 'YYYY-MM-DD')"


def generer_insert_doc(donnees, nom_fichier, nb_pages):
    org = donnees.get("organisation") or {}
    doc = donnees.get("document") or {}

    nom_org = nom_organisation(donnees)
    # id_org est généré par Oracle : on le retrouve via le nom de l'organisation
    id_org = (f"(SELECT id_org FROM organisation "
              f"WHERE nom = {formater_valeur_sql(nom_org)} FETCH FIRST 1 ROW ONLY)")

    type_contrat = doc.get("type_contrat")
    if type_contrat not in TYPES_CONTRAT:       # respecte le CHECK de la table
        type_contrat = "autre"

    titre = str(doc.get("titre") or "").strip() or Path(nom_fichier).stem   # TITRE NOT NULL
    version = doc.get("version")
    version = str(version)[:50] if version else None

    langue = str(doc.get("langue") or "").strip().lower()
    if not re.fullmatch(r"[a-z]{2}", langue):
        langue = "fr"

    # champs connus par Python, pas besoin du LLM
    format_ = Path(nom_fichier).suffix.lstrip(".").lower() or "pdf"
    nb_pages_sql = str(int(nb_pages)) if nb_pages else "NULL"

    return (
        f"INSERT INTO DOCUMENTS (ID_ORG, TYPE_CONTRAT, TITRE, VERSION, DATE_EFFET, FORMAT, NB_PAGES, LANGUE, NOM_FICHIER) "
        f"VALUES ({id_org}, {formater_valeur_sql(type_contrat)}, {formater_valeur_sql(titre[:255])}, "
        f"{formater_valeur_sql(version)}, {_date_oracle(doc.get('date_effet'))}, "
        f"{formater_valeur_sql(format_)}, {nb_pages_sql}, {formater_valeur_sql(langue)}, "
        f"{formater_valeur_sql(nom_fichier[:255])});"
    )


def formater_clob_sql(texte, taille=1000):
    """
    Texte long -> expression SQL CLOB sur une seule ligne.
    Oracle refuse un littéral > 4000 octets (ORA-01704) : on découpe en morceaux de `taille`
    caractères, concaténés avec ||, et les retours à la ligne deviennent CHR(10).
    """
    texte = re.sub(r"[\x00-\x09\x0b-\x1f]", " ", texte)   # caractères de contrôle parasites des PDF
    morceaux = []
    for i, ligne in enumerate(texte.split("\n")):
        if i > 0:
            morceaux.append("CHR(10)")
        for k in range(0, len(ligne), taille):
            morceau = ligne[k:k + taille].replace("'", "''")
            morceaux.append(f"TO_CLOB('{morceau}')")
    return " || ".join(morceaux)


def generer_insert_clause(clause, nom_fichier, theme):
    # id_doc est généré par Oracle : on le retrouve via le nom du fichier
    id_doc = (f"(SELECT id_doc FROM documents "
              f"WHERE nom_fichier = {formater_valeur_sql(nom_fichier[:255])} FETCH FIRST 1 ROW ONLY)")

    if theme is not None and theme not in THEMES:
        theme = "autre"

    article = clause.get("article")
    titre = clause.get("titre")
    page_debut = clause.get("page_debut")
    page_fin = clause.get("page_fin")

    return (
        f"INSERT INTO CLAUSE (ID_DOC, ORDRE, ARTICLE, TITRE, PAGE_DEBUT, PAGE_FIN, TEXTE, CATEGORIE_THEME) "
        f"VALUES ({id_doc}, {int(clause['ordre'])}, "
        f"{formater_valeur_sql(str(article)[:50] if article else None)}, "
        f"{formater_valeur_sql(str(titre)[:255] if titre else None)}, "
        f"{page_debut if page_debut else 'NULL'}, {page_fin if page_fin else 'NULL'}, "
        f"{formater_clob_sql(clause['texte'])}, {formater_valeur_sql(theme)});"
    )


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    # seulement les .pdf (évite .DS_Store sur Mac)
    fichiers = sorted(p for p in DOSSIER_PDFS.iterdir() if p.suffix.lower() == ".pdf")

    inserts_orga = {}   # nom de l'organisation -> INSERT (une seule fois par organisation)
    inserts_doc = []
    inserts_clause = []
    echecs = []

    for chemin_pdf in fichiers:
        print(f"\n-- {chemin_pdf.name}")
        try:
            res = decouper_document(str(chemin_pdf))
            if not res["clauses"]:
                raise ValueError("aucun texte extrait (PDF scanné ?)")

            premieres = res["clauses"][:NB_PAGES_ORGA]
            texte = clauses_en_texte(premieres)[:MAX_CHARS_LLM]

            plan = plan_pour_llm(res["clauses"])
            donnees = donnees_pour(chemin_pdf, texte, plan)

            # le doc d'abord : il lève une erreur si l'organisation n'a pas de nom
            insert_doc = generer_insert_doc(donnees, chemin_pdf.name, res["nb_pages"])
            themes = donnees.get("themes") or {}
            insert_clauses = [
                generer_insert_clause(c, chemin_pdf.name, themes.get(str(c["ordre"])))
                for c in res["clauses"]
            ]

            # tout est généré sans erreur : on ajoute
            nom_org = nom_organisation(donnees)
            inserts_orga.setdefault(nom_org, generer_insert_organisation(donnees))
            inserts_doc.append(insert_doc)
            inserts_clause.extend(insert_clauses)

        except Exception as e:
            echecs.append((chemin_pdf.name, str(e)))
            print(f"-- ERREUR : {e}")

    # ------------------------------------------------------------ écriture (mode "w" : pas de doublons)
    Path("organisation.sql").write_text("\n".join(inserts_orga.values()) + "\n", encoding="utf-8")
    Path("doc.sql").write_text("\n".join(inserts_doc) + "\n", encoding="utf-8")
    Path("clause.sql").write_text("\n".join(inserts_clause) + "\n", encoding="utf-8")

    # ------------------------------------------------------------ bilan
    print("\n" + "=" * 50)
    print(f"Organisations distinctes : {len(inserts_orga)}")
    print(f"INSERT documents générés : {len(inserts_doc)}/{len(fichiers)}")
    print(f"INSERT clauses générés   : {len(inserts_clause)}")
    for nom, raison in echecs:
        print(f"  échec : {nom} -> {raison}")
