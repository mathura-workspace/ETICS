import os
import json
import fitz  # PyMuPDF
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def extraire_texte_pdf(pdf_path):
    """Extrait le texte brut de chaque page du fichier PDF"""
    doc = fitz.open(pdf_path)
    texte = ""
    for num_page, page in enumerate(doc, start=1):
        texte += f"\n--- Page {num_page} ---\n{page.get_text()}"
    doc.close()
    return texte

def analyser_avec_llm(texte_pdf):
    """Envoie le texte extrait au LLM et retourne les données structurées en JSON."""
    prompt = f"""
    Voici le texte complet extrait d'un document bancaire :

    {texte_pdf[:15000]}

    Extrais les informations sous forme d'un objet JSON strict respectant la structure suivante :
    {{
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

# Execution du pipeline
if __name__ == "__main__":
    chemin_pdf = "2018_02_08_CGL_CARTE_BANCAIRE.pdf"
    
    print("1. Extraction du texte du PDF...")
    texte_brut = extraire_texte_pdf(chemin_pdf)
    
    print("2. Analyse et structuration via le LLM...")
    donnees_extraites = analyser_avec_llm(texte_brut)
    
    print("3. Résultat obtenu :")
    print(json.dumps(donnees_extraites, indent=2, ensure_ascii=False))