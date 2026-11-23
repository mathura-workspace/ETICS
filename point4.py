import oracledb

def inserer_json_en_base(donnees_json):
    conn = oracledb.connect(user="SYSTEM", password="oracle123", dsn="localhost/FREEPDB1")
    cursor = conn.cursor()

    # recup id de la banque dans organisation
    nom_org = donnees_json["organisation"]["nom"]
    cursor.execute("SELECT id_org FROM organisation WHERE nom = :1", [nom_org])
    id_org = cursor.fetchone()[0]

    # insérer le document et récupérer son id_doc
    var_id_doc = cursor.var(int)
    cursor.execute(
        "INSERT INTO documents (id_org, type_contrat, titre) VALUES (:1, :2, :3) RETURNING id_doc INTO :4",
        [id_org, donnees_json["type_contrat"], donnees_json["titre"], var_id_doc]
    )
    id_doc = var_id_doc.getvalue()[0]

    # insérer toutes les clauses d'un coup
    data_clauses = [
        (id_doc, c["ordre"], c["article"], c["titre"], c["texte"])
        for c in donnees_json["clauses"]
    ]
    cursor.executemany(
        "INSERT INTO clause (id_doc, ordre, article, titre, texte) VALUES (:1, :2, :3, :4, :5)",
        data_clauses
    )

    conn.commit()
    cursor.close()
    conn.close()
    print(f"Document {id_doc} et ses {len(data_clauses)} clauses insérés !")