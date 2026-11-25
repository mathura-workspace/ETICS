import re
from collections import Counter
from pathlib import Path 
import fitz  # PyMuPDF
import os
from groq import Groq
import json
from dotenv import load_dotenv
from pathlib import Path
from datetime import date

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

NB_CLAUSES_ORGA = 5   # nombre de premières clauses envoyées au LLM pour la table organisation
MAX_CHARS_LLM = 6000   # garde-fou : taille max du texte envoyé au LLM

TYPES_CONTRAT = ("convention_compte", "contrat_carte", "grille_tarifaire",
                 "banque_a_distance", "contrat_pret", "autre")  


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
    types = " | ".join(TYPES_CONTRAT) 

    prompt = f"""
    Voici le début d'un document bancaire (premières clauses) :

    {texte}

    Extrais les informations sous forme d'un objet JSON strict respectant la structure suivante :

    {{
      "organisation": {{
        "nom": "Nom de la banque (nom commercial, sans forme juridique)",
        "secteur": "Secteur concerné par le document (ex: Banque de détail)",
        "pays": "Pays d'émission du document"
      }},
      "document": {{
        "titre": "Titre du document",
        "type_contrat": "{types}",
        "version": "Version ou référence du document (ex: 'V3', 'Janvier 2024'), sinon null",
        "date_effet": "Date d'entrée en vigueur au format YYYY-MM-DD, sinon null",
        "langue": "Code langue ISO sur 2 lettres (ex: fr, en)"
      }}
    }}

    Règles :
    - Si une information n'apparaît pas dans le texte, mets null (n'invente rien).
    - type_contrat doit être exactement l'une des valeurs listées, 'autre' en cas de doute.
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
def formater_valeur_sql(valeur, max_len=None):  # (max_len : tronque à la taille de la colonne)
    if valeur is None or str(valeur).strip() == "":
        return "NULL"
    texte = str(valeur).strip() 
    if max_len: 
        texte = texte[:max_len] 
    # ' -> '' pour éviter les erreurs de syntaxe en sql
    texte_echappe = texte.replace("'", "''")
    return f"'{texte_echappe}'"
# exemple : "Caisse d'Épargne" -> "'Caisse d''Épargne'" -> VALUES ('Caisse d''Épargne')


def formater_clob_sql(texte, taille=1000):  
    """Texte long -> TO_CLOB('...') || TO_CLOB('...') (un littéral Oracle est limité à 4000 octets).""" 
    texte = texte.replace("\x00", "")  
    morceaux = [texte[i:i + taille] for i in range(0, len(texte), taille)] or [""]  
    return " || ".join("TO_CLOB('" + m.replace("'", "''") + "')" for m in morceaux)  

def _nom_org(donnees):  
    nom = ((donnees.get("organisation") or {}).get("nom") or "").strip()  
    if not nom:  
        raise ValueError("nom de l'organisation introuvable")  
    return nom[:255]  

# insert into en sql :
def generer_insert_organisation(donnees):
    org = donnees.get("organisation", {})
    
    nom = formater_valeur_sql(org.get("nom"))
    secteur = formater_valeur_sql(org.get("secteur"),100)
    pays = formater_valeur_sql(org.get("pays"),100)

    # requete
    sql = (
        f"INSERT INTO ORGANISATION (NOM, SECTEUR, PAYS) "
        f"VALUES ({nom}, {secteur}, {pays});"
    )
    return sql


def generer_insert_documents(donnees, nom_fichier, nb_pages):  
    doc = donnees.get("document", {}) 

    type_contrat = doc.get("type_contrat")  
    if type_contrat not in TYPES_CONTRAT:  # contrainte CHECK  
        type_contrat = "autre"  

    titre = (doc.get("titre") or "").strip() 

    try:  
        date_effet = date.fromisoformat(str(doc.get("date_effet")))  
        date_sql = f"TO_DATE('{date_effet.isoformat()}', 'YYYY-MM-DD')"  
    except ValueError:  
        date_sql = "NULL"  

    langue = (str(doc.get("langue") or "fr").strip().lower() or "fr")[:10]  
    id_org = f"(SELECT id_org FROM organisation WHERE nom = {formater_valeur_sql(_nom_org(donnees))})"  

    sql = ( 
        "INSERT INTO documents (id_org, type_contrat, titre, version, date_effet, "
        "format, nb_pages, langue, nom_fichier)\n"
        f"VALUES ({id_org}, {formater_valeur_sql(type_contrat)}, {formater_valeur_sql(titre, 255)}, "
        f"{formater_valeur_sql(doc.get('version'), 50)}, {date_sql}, 'pdf', {int(nb_pages)}, "
        f"{formater_valeur_sql(langue)}, {formater_valeur_sql(nom_fichier, 255)});"
    )  
    return sql

def generer_insert_clauses(clauses, nom_fichier):  
    """Un INSERT par clause. Le texte vient du PDF, il ne passe jamais par le LLM."""  
    id_doc = f"(SELECT id_doc FROM documents WHERE nom_fichier = {formater_valeur_sql(nom_fichier, 255)})"  
    inserts = []  
    for c in clauses:  
        inserts.append(
            "INSERT INTO clause (id_doc, ordre, article, titre, page_debut, page_fin, texte)\n"
            f"VALUES ({id_doc}, {c['ordre']}, {formater_valeur_sql(c['article'], 50)}, "
            f"{formater_valeur_sql(c['titre'], 255)}, {c['page_debut']}, {c['page_fin']}, "
            f"{formater_clob_sql(c['texte'])});"
        )  
    return inserts  


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    dossier_pdfs = Path("./pdfs")
    fichiers = sorted(dossier_pdfs.iterdir())
    sortie = Path("inserts.sql") 

    nb_ok = 0
    echecs = [] 

    with open(sortie, "w", encoding="utf-8") as f:  
        for chemin_pdf in fichiers:
            print(f"\n-- {chemin_pdf.name}")
            try:
                res = decouper_document(str(chemin_pdf))
                if not res["clauses"]:
                    raise ValueError("aucun texte extrait (PDF scanné ?)")

                premieres = res["clauses"][:NB_CLAUSES_ORGA]
                texte = clauses_en_texte(premieres)[:MAX_CHARS_LLM]

                donnees = analyser_avec_llm(texte)

                # on construit tout avant d'écrire : un PDF en erreur n'écrit rien  
                sql_org = generer_insert_organisation(donnees)  
                sql_doc = generer_insert_documents(donnees, chemin_pdf.name, res["nb_pages"])  
                sql_clauses = generer_insert_clauses(res["clauses"], chemin_pdf.name)  
            except Exception as e:
                echecs.append((chemin_pdf.name, str(e)))
                print(f"-- ERREUR : {e}")
                continue  

            f.write(f"-- {chemin_pdf.name} ({res['methode']}, {len(sql_clauses)} clauses)\n")  
            f.write(sql_org + "\n\n" + sql_doc + "\n\n")  
            f.write("\n\n".join(sql_clauses) + "\n\nCOMMIT;\n\n")  

            print(sql_org)
            print(sql_doc)  
            print(f"-- + {len(sql_clauses)} INSERT INTO clause (méthode : {res['methode']})")  
            nb_ok += 1

    # ------------------------------------------------------------ bilan
    print("\n" + "=" * 50)
    print(f"Fichiers traités : {nb_ok}/{len(fichiers)}  ->  {sortie}")  
    for nom, raison in echecs:
        print(f"  échec : {nom} -> {raison}")

