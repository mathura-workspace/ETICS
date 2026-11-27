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

## 3. Pipeline de génération SQL (`decoupage_clause.py`) — *Opérationnel*

Ce script remplace et fusionne `table_organisation.py` : il parcourt `./pdfs` (uniquement les `.pdf`, ce qui évite les `.DS_Store` sous Mac), découpe chaque document en clauses **localement** (PyMuPDF, sans LLM), puis fait **un seul appel LLM par PDF** pour extraire à la fois l'organisation, le document et les thèmes des clauses.

**Aucune connexion Oracle dans ce script** : il se contente d'écrire trois fichiers SQL, à exécuter ensuite dans cet ordre (les clés étrangères en dépendent) :

| Ordre | Fichier généré | Table |
|---|---|---|
| 1 | `organisation.sql` | `organisation` |
| 2 | `doc.sql` | `documents` |
| 3 | `clause.sql` | `clause` |

Les fichiers sont réécrits en mode `"w"` à chaque exécution : on peut relancer autant de fois que nécessaire sans créer de doublons.

### 3.1 Découpage en clauses (3 couches, de la plus précise à la plus grossière)

1. **Numérotation** : repère les lignes du type `Article 2`, `2.1`, `3.1.1` (`PATTERN_ARTICLE`) et ne garde que celles qui suivent l'ordre logique (`_filtrer_sequence`), ce qui élimine les dates (`08.02.2018`), montants et pourcentages.
2. **Style** : titres détectés par la taille de police ou le gras (titres sur plusieurs lignes fusionnés).
3. **Taille** (repli) : blocs d'environ 1500 caractères, coupés en fin de phrase. Ces blocs n'ont ni article ni titre.

Une couche est rejetée si elle produit moins de 3 clauses (`MIN_CLAUSES`) ou une clause de plus de `MAX_CHARS` caractères (passé de 5000 à **8000**). Le texte avant le premier titre devient un « Préambule » s'il dépasse 200 caractères.

### 3.2 Appel LLM unique par PDF

Le prompt demande un JSON strict contenant trois blocs :

* `organisation` : `nom`, `secteur`, `pays`
* `document` : `type_contrat`, `titre`, `version`, `date_effet` (`YYYY-MM-DD`), `langue`
* `themes` : un dictionnaire `{numéro de clause: thème}`

Le LLM reçoit les 3 premières clauses (6000 caractères max), le nom du fichier (indice utile pour le type et la version) et un **plan compact du document** (une ligne `ordre | article | titre` par clause, 60 clauses max). Le modèle utilisé est `openai/gpt-oss-120b` via Groq.

Ce que le LLM **ne fait pas** : `format`, `nb_pages` et `nom_fichier` viennent de Python ; le texte, les pages et l'ordre des clauses viennent du découpage local.

Thèmes autorisés (`THEMES`) : `definitions_objet`, `ouverture_fonctionnement_compte`, `moyens_paiement`, `tarification_frais`, `securite_responsabilite`, `modification_contrat`, `resiliation_cloture`, `donnees_personnelles`, `reclamation_mediation`, `autre`.

### 3.3 Robustesse

* **Réessai automatique sur erreur 429** (`RateLimitError`) : jusqu'à 5 tentatives avec attente croissante (20 s, 40 s, 60 s...).
* **Cache des réponses LLM** : chaque réponse est sauvegardée dans `cache_llm/<nom_du_pdf>.json`. Un PDF déjà traité ne refait aucun appel. Une entrée de cache sans les clés `document` et `themes` (ancienne version) est automatiquement refaite.
* **Pause de 8 s** après chaque vrai appel LLM (pas après un passage par le cache) pour lisser la consommation de tokens par minute.
* **Cohérence des trois fichiers** : si une erreur survient pendant la génération d'un PDF, ni son document ni ses clauses ne sont ajoutés.
* **Sortie en fin d'exécution** : nombre d'organisations distinctes, de documents et de clauses générés, plus la liste des échecs avec leur raison.

### 3.4 Génération des `INSERT`

* **Échappement** : `formater_valeur_sql` double les apostrophes (`Caisse d'Épargne` devient `'Caisse d''Épargne'`) et transforme les valeurs vides en `NULL`.
* **Liens entre tables** : `id_org` et `id_doc` sont générés par Oracle, donc les `INSERT` les retrouvent par sous-requête :
  * `documents.id_org` : `(SELECT id_org FROM organisation WHERE nom = '...' FETCH FIRST 1 ROW ONLY)`
  * `clause.id_doc` : `(SELECT id_doc FROM documents WHERE nom_fichier = '...' FETCH FIRST 1 ROW ONLY)`
* **Organisations dédoublonnées** : une seule ligne par nom de banque dans `organisation.sql` (sinon le sous-select retrouverait plusieurs lignes).
* **Valeurs normalisées pour respecter le schéma** :
  * `type_contrat` hors liste devient `'autre'` (respecte le `CHECK`) ;
  * `titre` vide devient le nom du fichier (`NOT NULL`) ;
  * `date_effet` n'est écrite en `TO_DATE('...', 'YYYY-MM-DD')` que si la date est réellement valide, sinon `NULL` ;
  * `langue` retombe sur `'fr'` si le code n'est pas sur 2 lettres ;
  * un thème hors liste devient `'autre'`, une clause au-delà de la 60e reçoit `NULL`.
* **Texte en CLOB** (`formater_clob_sql`) : Oracle refuse un littéral de plus de 4000 octets. Le texte est découpé en morceaux de 1000 caractères concaténés (`TO_CLOB('...') || TO_CLOB('...')`), les retours à la ligne deviennent `CHR(10)` (chaque `INSERT` tient sur une seule ligne) et les caractères de contrôle parasites des PDF sont supprimés.

### 3.5 Exécution des fichiers SQL

* Dans VS Code / SQL Developer : ouvrir une connexion, puis exécuter les trois fichiers dans l'ordre. Penser à `SET DEFINE OFF` : un `&` dans un texte déclencherait sinon une demande de variable.
* Depuis Python (`oracledb`) : lire chaque fichier ligne par ligne (un `INSERT` par ligne), retirer le `;` final, `cursor.execute(...)`, puis `commit()` à la fin.
* Piste d'amélioration : exécuter directement les `INSERT` depuis Python avec des variables liées (`:1`, `:2`...) plutôt que de passer par des fichiers, ce qui rendrait l'échappement et la limite des 4000 octets inutiles (approche déjà prévue dans `point4.py`).

---

## 27 NOVEMBRE : (fin du découpage + insertion annotation + golden dataset)

| # | Erreur | Cause | Solution |
|---|---|---|---|
| 1 | `Error code: 429 ... Rate limit reached ... tokens per minute (TPM): Limit 8000, Used 6618, Requested 1386` sur `ope10252-convention-palatine-my-premium-cg-accessibilite-01.pdf` (66/67 réussis) | Les 67 appels partent à la suite et dépassent la limite de 8000 tokens par minute du palier gratuit Groq. Le document n'était pas en cause. | Réessai automatique avec attente croissante, pause de 8 s entre appels, cache des réponses LLM. |
| 2 | Relancer le script aurait dupliqué les 66 lignes déjà écrites | Les fichiers `.sql` étaient ouverts en mode `"a"` (ajout) | Les `INSERT` sont accumulés en mémoire puis écrits en mode `"w"` en fin d'exécution. |
| 3 | `generer_insert_doc` appelée mais jamais définie | Fonction oubliée dans le fichier d'origine | Écrite après réception du schéma de la table `documents`. |
| 4 | Crainte d'un plantage « table organisation vide » | Confusion : le script n'a aucune connexion Oracle, il ne fait qu'écrire des fichiers. Le sous-select n'est évalué que quand Oracle exécute `doc.sql`. | Ordre d'exécution documenté (`organisation.sql`, `doc.sql`, `clause.sql`), DDL de la table `organisation` fourni. |
| 5 | `ORA-01704` (littéral trop long) prévu sur le texte des clauses | Un littéral SQL est limité à 4000 octets, alors qu'une clause peut atteindre plusieurs milliers de caractères (accents = plusieurs octets) | `formater_clob_sql` : découpage en morceaux de 1000 caractères avec `TO_CLOB` et `CHR(10)`. |
| 6 | `"themes": {}` pour `2018_02_08_CGL_CARTE_BANCAIRE.pdf`, alors que le PDF est bien structuré | Le découpage retombait sur le repli par taille (47 blocs sans article ni titre) : la couche numérotation était rejetée à cause d'une clause de 17 743 caractères (la Partie II et l'annexe repartent de « Article 1 », ce que la règle de séquence refusait comme un « recul »), et la couche style à cause d'une clause de 7 795 caractères. Le plan envoyé au LLM n'était donc qu'une suite de coupures en milieu de phrase. | Ajout des marqueurs de rupture `PARTIE` / `ANNEXE` / `DISPOSITIONS` qui remettent la séquence à zéro (138 clauses détectées au lieu de 109), nettoyage des titres (`: DEMARCHAGE` devient `DEMARCHAGE`), et `MAX_CHARS` relevé à 8000 (la plus longue clause, l'article 18.3, fait 5039 caractères). |
| 7 | `'NoneType' object has no attribute 'strip'` sur `2024-CGL_CONVENTION_CPT_PART_PDF.pdf` | Le LLM n'a pas trouvé le nom de la banque (`"nom": null`). Le repli `"BANQUE SANS NOM"` n'existait que dans `generer_insert_doc` ; le `main` relisait ensuite le nom brut (`None`). Il aurait aussi laissé `organisation.sql` avec un `NULL` alors que `doc.sql` cherchait `'BANQUE SANS NOM'`. | Fonction unique `nom_organisation()` utilisée dans les trois endroits (INSERT organisation, INSERT documents, clé de dédoublonnage). Tous les PDF sans banque détectée sont rattachés à la ligne `BANQUE SANS NOM`. |

---

## 5. Points de vigilance et pistes restantes

### Défauts connus du découpage (non corrigés)

* Le pied de page `1 / 9` est pris pour un « article 1 » (clause parasite de titre `/ 9`).
* Une fin de phrase passée à la ligne comme `4 ci-après` est prise pour un article 4 (observé dans l'annexe), ce qui fait rejeter le vrai article 4.
* L'article 1 de la Partie II (schémas internationaux) n'est pas détecté sur le PDF de test.
* Les titres écrits sur deux lignes sont tronqués à la première (`MODALITES D'UTILISATION`).

### Améliorations envisagées

1. **Ne plus rejeter une couche entière pour une seule clause trop longue** : garder les articles détectés et ne découper par taille que la clause concernée.
2. **Avertir quand `themes` revient vide** au lieu de le mettre silencieusement en cache.
3. **Limite de tokens** : le plan de clauses ajoute environ 1500 à 2000 tokens par appel. Des 429 sont donc probables sur un run complet (le réessai les absorbe, au prix d'un run plus long). Augmenter `PAUSE_ENTRE_APPELS` (par exemple 15 s) pour en limiter le nombre, ou utiliser un modèle plus léger (`llama-3.1-8b-instant`).
4. **Contrainte `UNIQUE (nom_fichier)`** sur `documents` : elle sécurise la liaison clause/document et crée un index qui accélère les milliers de sous-requêtes.
5. **Variantes de noms de banque** : « SG » et « Société Générale » créeraient deux organisations. Prévoir une normalisation (casse, accents, abréviations), en lien avec la note de nettoyage des données ci-dessus.
6. **Relance complète** : après toute modification du prompt ou du découpage, vider `cache_llm/` (ou le seul fichier du PDF concerné), car le cache ignore ces changements dès qu'il contient les clés `document` et `themes`.

### Suite du projet

* Exécuter `organisation.sql`, `doc.sql` et `clause.sql` dans Oracle, puis vérifier le comptage par table et les lignes rattachées à `BANQUE SANS NOM`.
* Peupler `annotation` (Golden Dataset, niveaux 0 à 3), puis `evaluation` et `score_document` avec le LLM et le RAG, comme décrit en début de document.


## 6. Journal d'avancement — Peuplement de la base Oracle (`insertion.py`)

### Travaux réalisés
* **Initialisation complète du schéma (`schema_bdd.sql`)** : exécution complète en tant que script (`F5`) dans Oracle afin d'activer les colonnes auto-incrémentées (`GENERATED BY DEFAULT AS IDENTITY` sur `id_org`, `id_doc`, `id_clause`, `id_annot`, etc.) et d'insérer les 6 critères éthiques de référence dans `categorie_toxicite`.
* **Peuplement de la table `organisation` (`organisation.sql`)** : insertion réussie des **41 organisations distinctes** via `oracledb` avec dédoublonnage en mémoire (fusion du doublon de casse `'BNP Paribas'` / `'BNP PARIBAS'`).
* **Peuplement des tables `documents` et `clause`** : exécution des scripts `doc.sql` et `clause.sql` (`10 361` clauses) via `insertion.py` avec validation par lots (`commit()` périodique + `commit()` final).
* **Peuplement de la table `annotation` (*Golden Dataset*)** : création et insertion des annotations humaines de référence (niveaux de toxicité de `0` à `3`) destinées à l'évaluation du LLM (matrice de confusion, F1-score) et au *few-shot prompting*.