DROP TABLE evaluation CASCADE CONSTRAINTS;
DROP TABLE annotation CASCADE CONSTRAINTS;
DROP TABLE categorie_toxicite CASCADE CONSTRAINTS;
DROP TABLE clause CASCADE CONSTRAINTS;
DROP TABLE documents CASCADE CONSTRAINTS;
DROP TABLE organisation CASCADE CONSTRAINTS;

CREATE TABLE organisation (
    id_org   NUMBER PRIMARY KEY,
    nom      VARCHAR(255) NOT NULL UNIQUE,
    secteur  VARCHAR(100),
    pays     VARCHAR(100)
);

CREATE TABLE documents (
    id_doc       NUMBER PRIMARY KEY,
    id_org       NUMBER NOT NULL REFERENCES organisation(id_org),
    type_contrat VARCHAR(100) NOT NULL
        CHECK (type_contrat IN ('convention_compte','contrat_carte','grille_tarifaire','banque_a_distance','autre')),
    titre        VARCHAR(255) NOT NULL,
    version      VARCHAR(50),
    date_effet   DATE,
    format       VARCHAR2(10) DEFAULT 'pdf' NOT NULL,
    nb_pages     NUMBER,
    langue       VARCHAR2(10) DEFAULT 'fr' NOT NULL,
    nom_fichier  VARCHAR(255)
--    hash_sha256  CHAR(64) UNIQUE,          -- évite de ré-importer deux fois le même PDF
--    date_import  TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE clause (
    id_clause       NUMBER PRIMARY KEY,
    id_doc          NUMBER NOT NULL REFERENCES documents(id_doc) ON DELETE CASCADE,
    ordre           NUMBER NOT NULL,        -- position dans le documents (utile si un article est sous-découpé)
    article         VARCHAR2(50),           -- ex. '2.3.1'
    titre           VARCHAR2(255),
    page_debut      NUMBER,
    page_fin        NUMBER,                 -- un article peut s'étendre sur plusieurs pages
    texte           CLOB NOT NULL,
    categorie_theme VARCHAR2(100),
    UNIQUE (id_doc, ordre)
);

CREATE TABLE categorie_toxicite (
    id_cat  NUMBER PRIMARY KEY,
    libelle VARCHAR2(100) NOT NULL UNIQUE,
    type    VARCHAR2(50),
    raison  VARCHAR2(500)
);

-- Golden dataset : annotations humaines (base du calcul précision/rappel et du kappa de Cohen)
CREATE TABLE annotation (
    id_annot    NUMBER PRIMARY KEY,
    id_clause   NUMBER NOT NULL REFERENCES clause(id_clause) ON DELETE CASCADE,
    id_cat      NUMBER NOT NULL REFERENCES categorie_toxicite(id_cat),
    annotateur  VARCHAR2(50) NOT NULL,
    niveau      NUMBER NOT NULL CHECK (niveau BETWEEN 0 AND 3),
    commentaire CLOB,
    date_annot  TIMESTAMP DEFAULT CURRENT_TIMESTAMP NOT NULL,
    UNIQUE (id_clause, id_cat, annotateur)
);

-- Prédictions du LLM (partie 2)
CREATE TABLE evaluation (
    id_eval        NUMBER PRIMARY KEY,
    id_clause      NUMBER NOT NULL REFERENCES clause(id_clause) ON DELETE CASCADE,
    id_cat         NUMBER NOT NULL REFERENCES categorie_toxicite(id_cat),
    niveau         NUMBER NOT NULL CHECK (niveau BETWEEN 0 AND 3),
    score          NUMBER,
    justification  CLOB,
    modele         VARCHAR2(100),
    prompt_version VARCHAR2(50),            -- pour comparer plusieurs versions de prompt
    date_eval      TIMESTAMP DEFAULT CURRENT_TIMESTAMP NOT NULL
);

-- Oracle n'indexe pas automatiquement les clés étrangères
CREATE INDEX idx_documents_org   ON documents(id_org);
CREATE INDEX idx_clause_doc     ON clause(id_doc);
CREATE INDEX idx_eval_clause    ON evaluation(id_clause);
CREATE INDEX idx_eval_cat       ON evaluation(id_cat);
CREATE INDEX idx_annot_clause   ON annotation(id_clause);

-- Les 6 critères éthiques du sujet
INSERT INTO categorie_toxicite (id_cat, libelle, type, raison) VALUES (1, 'equilibre_parties',    'ethique', 'Déséquilibre significatif entre les droits et obligations de la banque et du client');
INSERT INTO categorie_toxicite (id_cat, libelle, type, raison) VALUES (2, 'transparence',         'ethique', 'Clause peu claire, technique, incohérente ou renvoyant à des informations non fournies');
INSERT INTO categorie_toxicite (id_cat, libelle, type, raison) VALUES (3, 'justice_equite',       'ethique', 'Clause excessivement favorable au professionnel');
INSERT INTO categorie_toxicite (id_cat, libelle, type, raison) VALUES (4, 'personnes_vulnerables','ethique', 'Clause pouvant désavantager une personne âgée, en difficulté financière ou peu instruite');
INSERT INTO categorie_toxicite (id_cat, libelle, type, raison) VALUES (5, 'donnees_personnelles', 'ethique', 'Usage, partage ou transfert de données personnelles peu encadré');
INSERT INTO categorie_toxicite (id_cat, libelle, type, raison) VALUES (6, 'discrimination',       'ethique', 'Traitement différencié sans justification suffisante (ex. décision automatisée)');

COMMIT;