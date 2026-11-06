chatbot récupère un pdf d'un utilisateur pour lui attribuer un score de toxicité (CHATBOT)

Pour ça, il va baser sa justification sur les scores qu'on a attribué aux 75 pdfs via l'api externe (RAG)

Pour fiabiliser ça, on va 1) donner au llm des exemples qu'on aura fait manuellement (human in the loop) + 2) évaluer les performances de notre llm avec golden dataset + mesure (matrice de conf f1-score etc) 
ps : utiliser le schéma bdd pour demander le format au llm (au lieu de juste faire article : num_page: etc)

idée pour score toxicité :
fonction du nb d'occ de termes toxiques (ex "sans préavis")
fonction de l'intensité de la toxicité (ex certains termes sont très grave comme notion raciste)
Et ça il faut le mettre dans le prompt -> dans le rôle du llm
(faudra-t-il adapter prompt pour chaque type ?)