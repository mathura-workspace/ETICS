import os
from groq import Groq
import json
import fitz  # PyMuPDF
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def extraire_texte_pdf(pdf_path):
    """Extrait le texte brut de chaque page du fichier PDF"""
    doc = fitz.open(pdf_path)
    texte = ""
    for num_page, page in enumerate(doc, start=1):
        texte += f"\n--- Page {num_page} ---\n{page.get_text()}"
    doc.close()
    return texte

def analyser_avec_llm(texte_pdf):

    prompt = f"""
    Voici le texte complet extrait d'un document bancaire :

    {texte_pdf}

    Extrais les informations sous forme d'un objet JSON strict respectant la structure suivante :
    
    {{
      "organisation": {{
        "nom": "Nom de la banque",
        "secteur":"Secteur concerné par le document",
        "pays": "Pays d'émission du document"
      }},

      "titre": "Titre du document",
      "type_contrat": "convention_compte | contrat_carte | grille_tarifaire | autre",
      "clauses": [
        {{
          "ordre": 1,
          "article": "Numéro ou identifiant de l'article (ex: 3.1)",
          "titre": "Titre de la clause/article",
          "texte": "Résumé ou extrait exact de la clause"
        }}
      ]
    }}
    """
    
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": "Tu es un assistant spécialisé dans l'extraction de données juridiques en JSON."},
            {"role": "user", "content": prompt}
        ],
        response_format={"type": "json_object"}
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

# boucle sur tous les fichiers
dossier_pdfs = Path("./pdfs")

for chemin_pdf in dossier_pdfs.iterdir():
    print(f"\n Fichier : {chemin_pdf.name}")

    print("1. Extraction du texte du PDF")
    texte_brut = extraire_texte_pdf(chemin_pdf)

    print("2. Analyse et structuration via le LLM")
    donnees_extraites = analyser_avec_llm(texte_brut)

    print("3. Génération du SQL pour la table organisation :")
    requete_sql = generer_insert_organisation(donnees_extraites)
    print(requete_sql)