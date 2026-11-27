import oracledb

conn = oracledb.connect(user="etics", password="etics", dsn="localhost/FREEPDB1")
cursor = conn.cursor()

requetes_uniques = set()
with open('organisation.sql', 'r', encoding='utf-8') as file:
    for line in file:
        requetes_uniques.add((line.strip()).upper())

for i,requete_sql in enumerate(requetes_uniques):
    cursor.execute(requete_sql)
    if i % 20 == 0:
        conn.commit()
        print(f"{i} organisation insérées...")


print("----" * 20)
with open('doc.sql', 'r', encoding='utf-8') as file:
    for i,line in enumerate(file):
        doc_sql = (line.strip()).upper()
        cursor.execute(doc_sql)
        if i % 30 == 0:
            conn.commit()
            print(f"{i} documents insérées...")

print("----" * 20)
with open('clause.sql', 'r', encoding='utf-8') as file:
    for i,line in enumerate(file):
        clause_sql = line.strip()
        cursor.execute(clause_sql)
        if i % 3000 == 0:
            conn.commit()
            print(f"{i} clauses insérées...")
conn.commit()
cursor.close()
conn.close()