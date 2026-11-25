import re
from collections import Counter
from pathlib import Path 
import fitz  # PyMuPDF
import os
from groq import Groq
import json
from dotenv import load_dotenv
from pathlib import Path

MOIS = (r"(janvier|février|fevrier|mars|avril|mai|juin|juillet|août|aout|"
        r"septembre|octobre|novembre|décembre|decembre)")

# \d{1,2} : élimine déjà 08.02.2018 (2018 = 4 chiffres)
PATTERN_ARTICLE = re.compile(
    r"^\s*(?:Article\s+)?(\d{1,2}(?:\.\d{1,2}){0,3})[\.\)\-–]?\s+(\S.{2,120})$",
    re.IGNORECASE,
)

MIN_CLAUSES = 3        # en dessous : on considère que la couche a échoué
MAX_CHARS = 5000       # une "clause" plus longue : on considère que la couche a échoué
TAILLE_CHUNK = 1500    # taille cible pour la couche 3
MIN_PREAMBULE = 200    # texte avant le 1er article gardé comme "Préambule" s'il est assez long

NB_PAGES_ORGA = 3   # nombre de premières pages envoyées au LLM pour la table organisation
MAX_CHARS_LLM = 6000   # garde-fou : taille max du texte envoyé au LLM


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


def _filtrer_sequence(cands):
    """Garde les candidats dont la numérotation suit l'ordre (1, 1.1, 2, ...)."""
    gardes, prev = [], None
    for c in cands:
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
        m = PATTERN_ARTICLE.match(l["texte"])
        if not m:
            continue
        titre = m.group(2).strip()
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
            "titre": m.group(2).strip() if m else t,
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
################################################################################
################################################################################
# FUSION AVEC TABLE_ORGANISATION
################################################################################
################################################################################
################################################################################

def clauses_en_texte(clauses):
    return "\n\n".join(
        f"[Article {c['article'] or '?'} - {c['titre'] or ''} - p.{c['page_debut']}]\n{c['texte']}"
        for c in clauses
    )



load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def analyser_avec_llm(texte):

    prompt = f"""
    Voici le début d'un document bancaire (premières clauses) :

    {texte}

    Extrais les informations sous forme d'un objet JSON strict respectant la structure suivante :

    {{
      "organisation": {{
        "nom": "Nom de la banque",
        "secteur": "Secteur concerné par le document",
        "pays": "Pays d'émission du document"
      }}
    }}

    Si une information n'apparaît pas dans le texte, mets null.
    """

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": "Tu es un assistant spécialisé dans l'extraction de données juridiques en JSON."},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)


# demander direct format sql -> souci avec ' -> donc on fait une clé "organisation" -> formater en python pour éviter les ' ->  faire les insert

# formater : de variable python à chaine de caract sql
def formater_valeur_sql(valeur):
    if valeur is None or str(valeur).strip() == "":
        return "NULL"
    # ' -> '' pour éviter les erreurs de syntaxe en sql
    texte_echappe = str(valeur).replace("'", "''")
    return f"'{texte_echappe}'"
# exemple : "Caisse d'Épargne" -> "'Caisse d''Épargne'" -> VALUES ('Caisse d''Épargne')

# insert into en sql :
def generer_insert_organisation(donnees):
    org = donnees.get("organisation", {})
    
    nom = formater_valeur_sql(org.get("nom"))
    secteur = formater_valeur_sql(org.get("secteur"))
    pays = formater_valeur_sql(org.get("pays"))

    # requete
    sql = (
        f"INSERT INTO ORGANISATION (NOM, SECTEUR, PAYS) "
        f"VALUES ({nom}, {secteur}, {pays});"
    )
    return sql


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    dossier_pdfs = Path("./pdfs")
    fichiers = sorted(dossier_pdfs.iterdir())

    nb_ok = 0
    echecs = []  

    for chemin_pdf in fichiers:
        print(f"\n-- {chemin_pdf.name}")
        try:
            res = decouper_document(str(chemin_pdf))
            if not res["clauses"]:
                raise ValueError("aucun texte extrait (PDF scanné ?)")

            premieres = res["clauses"][:NB_PAGES_ORGA]
            texte = clauses_en_texte(premieres)[:MAX_CHARS_LLM]

            donnees = analyser_avec_llm(texte)
            insert_organisation = generer_insert_organisation(donnees)
            with open("organisation.sql", "a",encoding="utf-8") as f:
                f.write(f"{insert_organisation}\n")
                f.flush()
            insert_doc = generer_insert_doc(donnees)
            with open("doc.sql", "a",encoding="utf-8") as f:
                f.write(f"{insert_doc}\n")
                f.flush()
            nb_ok += 1


        except Exception as e:
            echecs.append((chemin_pdf.name, str(e)))
            print(f"-- ERREUR : {e}")

    # ------------------------------------------------------------ bilan
    print("\n" + "=" * 50)
    print(f"INSERT générés : {nb_ok}/{len(fichiers)}")
    for nom, raison in echecs:
        print(f"  échec : {nom} -> {raison}")