SELECT * FROM organisation;
SELECT * FROM documents;
SELECT * FROM clause WHERE TEXTE LIKE '%À cet effet%';
SELECT * FROM clause WHERE ID_CLAUSE = 1604;
SELECT * FROM annotation ORDER BY ID_ANNOT; 


SELECT 
    a.id_clause,
    ct.libelle AS categorie_toxicite,
    a.niveau,
    c.texte
FROM 
    annotation a
JOIN 
    clause c ON a.id_clause = c.id_clause
JOIN 
    categorie_toxicite ct ON a.id_cat = ct.id_cat
ORDER BY 
    a.id_clause, 
    ct.libelle;
-- Supprimer version de la table documents 


