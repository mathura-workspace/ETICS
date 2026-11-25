chatbot récupère un pdf d'un utilisateur pour lui attribuer un score de toxicité (CHATBOT)

Pour ça, il va baser sa justification sur les scores qu'on a attribué aux 75 pdfs via l'api externe (RAG)

Pour fiabiliser ça, on va 1) donner au llm des exemples qu'on aura fait manuellement (human in the loop) + 2) évaluer les performances de notre llm avec golden dataset + mesure (matrice de conf f1-score etc) 
ps : utiliser le schéma bdd pour demander le format au llm (au lieu de juste faire article : num_page: etc)

idée pour score toxicité :
fonction du nb d'occ de termes toxiques (ex "sans préavis")
fonction de l'intensité de la toxicité (ex certains termes sont très grave comme notion raciste)
Et ça il faut le mettre dans le prompt -> dans le rôle du llm
(faudra-t-il adapter prompt pour chaque type ?)


---

Ce projet vise à extraire automatiquement les clauses de contrats bancaires au format PDF, à les structurer dans une base de données relationnelle (**Oracle**), puis à évaluer leur niveau de toxicité éthique via un LLM et un système **RAG** (Chatbot d'analyse de contrats).

---

## 1. Architecture actuelle du dépôt

```text
ETICS/
├── pdfs/                   # Corpus de documents bancaires nettoyé (doublons supprimés)
├── schema_bdd.sql          # Script DDL de création des tables et des 6 critères éthiques (Oracle)
├── extraction.py           # Prototype d'extraction PDF -> JSON via PyMuPDF et l'API Groq
├── table_organisation.py   # Script parcourant ./pdfs pour générer les INSERT INTO organisation
├── point4.py               # Module d'insertion en base (oracledb) pour documents et clause
├── requirements.txt        # Dépendances Python du projet
└── .env                    # Clé API Groq (GROQ_API_KEY) - non versionné
```

---

## 2. Prérequis et Installation

### Dépendances Python (`requirements.txt`)
* `pymupdf` (`fitz`) : extraction du texte brut page par page depuis les PDF.
* `groq` : appels au LLM pour la structuration JSON des documents juridiques.
* `python-dotenv` : chargement sécurisé de `GROQ_API_KEY`.
* `oracledb` : connecteur Python vers la base de données Oracle (`localhost/FREEPDB1`).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

### Étape 1 : Nettoyage du corpus (`./pdfs`) — *Terminé*
* Suppression des 5 doublons exacts et de l'une des deux grilles tarifaires quasi identiques des coffres-forts de Monaco.
* Gestion des fichiers scannés ou illisibles (`bf.pdf`, `pret.pdf`).

### Étape 2 : Schéma de la base de données (`schema_bdd.sql`) — *Terminé*
Création du modèle relationnel sous Oracle comprenant :
* **`organisation`** : banques et organismes émetteurs (`id_org`, `nom`, `secteur`, `pays`).
* **`documents`** : métadonnées des contrats (`id_doc`, `id_org`, `type_contrat`, `titre`, `version`, `date_effet`, `nb_pages`, `nom_fichier`...) avec contrainte `CHECK` incluant `contrat_pret`.
* **`clause`** : découpage structuré des articles (`id_clause`, `id_doc`, `ordre`, `article`, `titre`, `page_debut`, `page_fin`, `texte`, `categorie_theme`).
* **`categorie_toxicite`** : pré-remplie avec les 6 critères éthiques du sujet (`equilibre_parties`, `transparence`, `justice_equite`, `personnes_vulnerables`, `donnees_personnelles`, `discrimination`).
* **`annotation`** : annotations humaines constituant le *Golden Dataset* (niveaux de `0` à `3`).
* **`evaluation`** : prédictions et justifications générées par le LLM.
* **`score_document`** : synthèse du score global et du niveau maximal de toxicité par document.

### Étape 3 : Peuplement de la table `organisation` (`table_organisation.py`) — *En cours*
* Parcours automatique du dossier `./pdfs` via `pathlib.Path.iterdir()`.
* Extraction du texte brut et interrogation du LLM pour récupérer `nom`, `secteur` et `pays` au format JSON strict.
* Formatage sécurisé en Python (`formater_valeur_sql`) avec échappement des apostrophes (`'` $\rightarrow$ `''`) et gestion des valeurs nulles (`NULL`) afin de générer des requêtes `INSERT INTO ORGANISATION` valides.
* *Note technique :* Pensez à limiter l'extrait envoyé au LLM (ex. `texte_pdf[:3000]`) et à utiliser un modèle léger (`llama-3.1-8b-instant`) pour ne pas dépasser le quota journalier gratuit (TPD) de l'API Groq.

### Étape 4 : Module d'insertion automatique (`point4.py`) — *Prêt*
Fonction `inserer_json_en_base(donnees_json)` utilisant `oracledb` :
1. Récupère l'`id_org` correspondant au nom de la banque dans `organisation`.
2. Insère le contrat dans `documents` et récupère l'identifiant auto-généré via `RETURNING id_doc INTO :4`.
3. Insère l'ensemble des clauses associées en une seule opération via `cursor.executemany(...)`.

---





nettoyage des données : normalisation (maj, accents etc) + suppr doublons etc