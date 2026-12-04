import oracledb
import pandas as pd

def formater_valeur_sql(valeur):
    """Variable python -> littéral SQL. "Caisse d'Épargne" -> 'Caisse d''Épargne'"""
    if valeur is None or str(valeur).strip() == "":
        return "NULL"
    texte_echappe = str(valeur).replace("'", "''")
    return f"'{texte_echappe}'"


conn = oracledb.connect(user="test", password="MDP123456", dsn="localhost/XEPDB1")
cursor = conn.cursor()

df = pd.read_csv("annotations_A_golden.csv", sep = ";", encoding="utf-8")


requete_toxicite = "SELECT id_cat,libelle FROM categorie_toxicite"
categorie_toxicite = pd.read_sql(requete_toxicite, conn)

liste_cat_tox = dict(zip(
    categorie_toxicite["ID_CAT"],
    categorie_toxicite["LIBELLE"]
))

liste_requete_sql = []
for index, ligne in df.iterrows():
    
    id_clause = ligne["id_clause"]
    annotateur = ligne["Annotateur"]
    commentaire = ligne["commentaire"]
    commentaire = formater_valeur_sql(commentaire.replace(",", " +").replace(";", "+"))
    for key, categorie in liste_cat_tox.items() : 
        valeur = ligne[categorie]

        requete_sql = (
            "INSERT INTO ANNOTATION "
            "(ID_CLAUSE, ID_CAT, ANNOTATEUR, NIVEAU, COMMENTAIRE) "
            f"VALUES ({int(id_clause)}, {int(key)}, '{annotateur}', "
            f"{valeur}, {commentaire})"
        )

        liste_requete_sql.append(requete_sql)
        

for i,requete_sql in enumerate(liste_requete_sql):
    cursor.execute(requete_sql)
    if i % 400 == 0:
        conn.commit()
        print(f"{i} annotations insérées...")
conn.commit()
cursor.close()
conn.close()