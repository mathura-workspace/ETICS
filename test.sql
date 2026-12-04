SELECT * FROM organisation;
SELECT * FROM documents;
SELECT * FROM clause WHERE TITRE LIKE 'Modification%';
SELECT * FROM clause ;
SELECT * FROM annotation ORDER BY ID_ANNOT; 

SELECT ID_DOC, score_global FROM score_document WHERE EST_TOXIQUE = 1;


WITH scores_clauses AS (
    SELECT
        id_clause,
        MAX(niveau) AS niveau_max,
        ROUND(SUM(score) / 4.8, 3) AS score_global_clause
    FROM evaluation
    GROUP BY id_clause
)
SELECT
    c.id_clause,
    s.niveau_max,
    s.score_global_clause,
    c.texte

FROM clause c
JOIN scores_clauses s ON s.id_clause = c.id_clause
WHERE c.id_doc = 34
ORDER BY c.ordre;

SELECT COUNT(DISTINCT id_clause) AS nb_clauses, COUNT(*) AS nb_evaluations FROM evaluation;