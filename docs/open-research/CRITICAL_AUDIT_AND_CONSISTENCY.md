# Audit critique et cohérence

## Périmètre

Lecture locale des trois exports quatre moteurs, du CSV, des six PDF, du bundle portable, du handoff, du journal et des README / changelog indiqués. Les PDF ont été extraits par Python avec PyMuPDF. Pages, métadonnées et SHA-256 ont été relevés sur les fichiers présents. Aucun benchmark, build ou serveur n’a été exécuté. Les dépôts distants n’ont pas été interrogés.

## Concordance des mesures

| Sujet | Preuve locale | Lecture critique |
|---|---|---|
| Succès sur trois modèles | JSON agrégé et comparatifs PDF, p. 5 du quatre moteurs | SlabStudio 3/3, LM Studio, Jan et Unsloth 1/3 chacun. Succès de génération sur les modèles retenus, pas taux de réussite général. |
| RAM SlabStudio | JSON agrégé, PDF quatre moteurs p. 5 | Flint court 71,55 %, moyen 71,64 %. NemoChonk court 71,57 %, moyen 71,43 %. Ces valeurs sont des pics système par ligne. |
| Batterie v3.9 | README SlabLLM, README français, README SlabStudio public et profil indiquent 72,9 % ; JSON principal max 72,9792 % | À une décimale, arrondir à 73,0 %. Le rapport technique p. 20 indique 72,9 %. Corriger l’arrondi ou préciser une troncature. Le comparatif quatre moteurs a un autre périmètre. |
| Petit LFM2.5 moyen | JSON agrégé et PDF quatre moteurs p. 5 | SlabStudio 25,215, Jan 22,582, Unsloth 21,643, LM Studio 20,075 jetons/s. Le dernier chiffre est une estimation client. |
| Petit LFM2.5 court | JSON agrégé et PDF duel p. 6 | Unsloth TTFT 1 221,4 ms, LM Studio 1 284,7 ms, SlabStudio 1 587,0 ms. LM Studio produit 23 jetons, SlabStudio 64. |
| Échecs | JSON agrégé, PDF quatre moteurs p. 5 | LM Studio Flint 99,67 % watchdog, Nemo refus OOM. Jan architectures inconnues. Unsloth Flint 99,08 %, Nemo 98,23 %. Un arrêt ne fournit aucun débit. |
| ISA | Versions JSON et PDF quatre moteurs p. 1 | LM Studio AVX2 ; Jan et Unsloth icelake, SlabStudio AVX-512. Le chemin ISA similaire ne contrôle pas la version du moteur ni les paramètres. |
| Exactitude | Rapport technique p. 19–21 et journal | 32 160 comparaisons par type sur les variantes rapportées, zéro différence. max_lp_diff=0,000000 sur les logprobs sélectionnés des tests concernés. Flint long v3.9 : MD5 identique, logprobs non comparés sur ces passages. |
| Portable | SHA256SUMS.txt et comptage local | 202 408 411 octets, soit 193,03 MiB avec data et logs. Hors ces deux dossiers : 202 139 650 octets, soit 192,77 MiB, arrondis à 192,8 MiB comme dans le journal. Le manifeste couvre 23 fichiers, tous conformes. |
| Serveur | Manifeste portable et JSON v3.9 | SHA-256 CE1991094417C64B9AAC0F7DA756821E52122DEEFD5B8BB2E03EC5E4A6AC22E5. Le hash identifie le binaire, pas son comportement sur une autre machine. |
| Versions | JSON agrégé, PDF quatre moteurs p. 1 | SlabStudio portable v3.9 ; LM Studio 0.4.32.0, runtime AVX2 2.90.0 ; Jan 0.8.8 ; Unsloth 0.1.940-beta, paquet 2026.12.13, b13171-mix-036ab38. |

## Inventaire des PDF

Auteur déclaré Malik Belkacemi (MlkBlk-IT). Métadonnées de titre et dates de création internes relevées par PyMuPDF. Les dates ci-dessous sont celles des métadonnées, sans garantie d’horodatage externe.

| Fichier | Pages | Création locale | SHA-256 |
|---|---:|---|---|
| Desktop_4Engines_Comparison_v3.9_EN.pdf | 5 | 20261223171001 | a30f00dfc051808305ef54e8ec92f5210d8b985dbdc16c090817f652c2ed6509 |
| Desktop_4Engines_Comparison_v3.9_FR.pdf | 5 | 20261223171000 | 58c5a3800819dd9015caaa89f932ab14f42e8d44c04680e1b60bb220a967665b |
| LMStudio_vs_SlabStudio_v3.9_EN.pdf | 8 | 20261223163610 | d6bf823b015b259657835cef4c196c20651fe8345531c59451abc039636e81c9 |
| LMStudio_vs_SlabStudio_v3.9_FR.pdf | 8 | 20261223163610 | 0ce9923af888bba3fb1ea60680a2d7c1e674c838fb0aea93cff4d052af7e3923 |
| SlabLLM_Technical_Report_v3.9_EN.pdf | 25 | 20261223133303 | 3c267c3256dd78d7947c4d6d096fccc2ad63c6f8d28eee70dea895c1503cdaf7 |
| SlabLLM_Technical_Report_v3.9_FR.pdf | 25 | 20261223133258 | f9c88efbbb25c5a34932f3a88c21116f6fa8c23d12d9cf6f0b70e269a6621ae3 |

## Attaques méthodologiques prioritaires

1. Une seule machine de 32 Go. Aucun résultat sur l’Asus 16 Go / GPU 4 Go ni sur les disques D:/E:/F:.
2. Une passe par cellule, sans intervalle de confiance. La batterie réutilise SlabStudio et LM Studio d’une session antérieure. Cache disque, charge Windows et ordre des essais peuvent influer.
3. LM Studio utilise AVX2 et une estimation client, sans ignore_eos. Les threads ne sont pas harmonisés. Même pour Jan et Unsloth sur icelake, versions, réglages et intégration diffèrent.
4. Jan exigeait une correction temporaire du chemin F:/Jan-data et des liens symboliques. Les architectures flint et nemochonk étaient inconnues du worker testé. Cette limite de compatibilité ne mesure pas sa vitesse sur ces architectures.
5. Unsloth était installé avec Vulkan et testé avec GPU désactivé. Les seuils d’arrêt différaient entre logiciels. Un pic échantillonné ne prouve pas une limite absolue de RAM ou une absence de swap.
6. Le contrôle de sortie ne mesure ni qualité des réponses ni égalité de tous les logits. Le gain propre de la fusion gate/up n’a pas été isolé.
7. Aucune reproduction indépendante documentée dans ces sources. Les résultats et le rapport proviennent du même auteur.

## Ce qui résiste

Sur ce matériel, SlabStudio a généré sur les trois fichiers, dont les deux grands modèles. La comparaison LFM2.5 moyen avec Jan et Unsloth utilise des chemins CPU icelake, mais reste une observation unique. Les tests unitaires de finition R et les comparaisons d’exactitude ciblées apportent une preuve technique limitée aux types et sorties testés. Les journaux conservent aussi le Flint long lent à 3,532 jetons/s, contre 7,250 et 7,123 lors des répétitions.

## Corrections proposées aux sources hors dossier

- Les README et le rapport technique affichent 72,9 % pour un maximum de 72,9792 % dans le JSON principal. Uniformiser à 73,0 % si l’arrondi usuel est retenu.
- Le journal conserve les anciennes empreintes des PDF quatre moteurs, puis les empreintes finales. Utiliser celles du présent inventaire pour les fichiers actuels.
- Le changelog décrit v3.9 comme non publiée. Le statut réel de publication distante n’a pas été vérifié.
- Le README SlabStudio public contient une ancienne mention « NOT MEASURED » pour les duels et une description de preview v6.2.0. Préciser la portée des comparatifs v3.9 et distinguer les versions.
- Le rapport quatre moteurs représente l’absence de débit par une barre à zéro. Préférer une mention sans mesure pour éviter de confondre refus et débit nul.
- Les affirmations de couverture universelle des familles dans les README dépassent les essais rapportés. Documenter les familles effectivement vérifiées.
- Les rapports techniques mêlent les résultats historiques v3.4–v3.8 et la mise à jour v3.9. Conserver les protocoles et références propres à chaque section. Les affirmations de zéro écriture de poids nécessitent une mesure d’écriture explicite pour être généralisées.

## Limites de l’audit

Les SHA-256 et pages ont été vérifiés sur disque. Le texte extrait ne remplace pas une inspection visuelle de chaque page. Les paramètres et résultats sont ceux des exports. Aucun résultat externe ni état GitHub distant n’a été vérifié.
