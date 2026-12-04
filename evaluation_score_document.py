import json
import oracledb

with open("evaluations.json", "r", encoding="utf-8") as f:
    data = json.load(f)

modele = data["modele"]
prompt_version = data["prompt_version"]

conn = oracledb.connect(user="test", password="MDP123456", dsn="localhost/XEPDB1")
cursor = conn.cursor()

# Références existantes, chargées une seule fois
cursor.execute("SELECT libelle, id_cat FROM categorie_toxicite")
categories_map = dict(cursor.fetchall())

cursor.execute("SELECT id_doc FROM documents")
docs_existants = {r[0] for r in cursor.fetchall()}

cursor.execute("SELECT id_clause, id_doc FROM clause")
clauses_existantes = {r[0]: r[1] for r in cursor.fetchall()}

rows_score_doc = []
rows_eval = []

for doc in data["documents"]:
    id_doc = doc["document"]["id_doc"]
    if id_doc not in docs_existants:
        continue

    sd = doc["score_document"]
    rows_score_doc.append((
        id_doc,
        sd["score"],
        sd["detail"]["gravite"],
        1 if sd["toxique"] else 0,
        sd["methode"],
        modele,
    ))

    for clause in doc["clauses"]:
        id_clause = clause["id_clause"]
        if clauses_existantes.get(id_clause) != id_doc:
            continue

        for ev in clause["evaluations"]:
            nom_cat = ev["categorie"]
            if nom_cat not in categories_map:
                raise ValueError(f"Catégorie inconnue : {nom_cat!r} (clause {id_clause})")

            justification = (ev.get("justification") or "").strip() or None
            rows_eval.append((
                id_clause,
                categories_map[nom_cat],
                ev["niveau"],
                ev["score"],
                justification,
                modele,
                prompt_version,
            ))

try:
    cursor.executemany(
        """INSERT INTO score_document
               (id_doc, score_global, gravite, est_toxique, methode_calcul, modele)
           VALUES (:1, :2, :3, :4, :5, :6)""",
        rows_score_doc,
    )
    print(f"{len(rows_score_doc)} scores de documents insérés")

    cursor.executemany(
        """INSERT INTO evaluation
               (id_clause, id_cat, niveau, score, justification, modele, prompt_version)
           VALUES (:1, :2, :3, :4, :5, :6, :7)""",
        rows_eval,
    )
    print(f"{len(rows_eval)} évaluations insérées")

    conn.commit()
    print("Commit OK")
finally:
    cursor.close()
    conn.close()