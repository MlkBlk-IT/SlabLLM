# Recherche, projections et applications

## État des connaissances locales

Le rapport v3.9 documente un cache d’experts borné, des lectures NVMe et des chemins de calcul sur les poids GGUF. Les corrections et les résultats sont décrits dans WAKEUP_REPORT_V39.md. Les mesures ne permettent pas d’attribuer un gain isolé à la fusion gate/up.

Les pistes de veille indiquées pour comparaison sont JustVugg/colibri, Helldez/BigMoeOnEdge, sqliteai/warp, FareedKhan-dev/kimi-k3-in-c, argodrive, slipstream et KUDA/ewokos. Les sources locales consultées ne suffisent pas à vérifier leurs versions, leurs résultats ni une filiation technique précise. Aucune comparaison de performance ou attribution d’inspiration à ces projets n’est affirmée ici. Une revue de leurs dépôts, licences et protocoles est nécessaire avant de publier un état de l’art daté.

## Différenciation à examiner

La proposition SlabLLM associe un budget RAM système, le chargement d’experts depuis NVMe et des contrôles de sortie sur GGUF. Son intérêt relatif dépend des modèles, des quantifications, du stockage et du runtime. Une comparaison avec les pistes de veille exige les mêmes modèles, prompts, limites mémoire, matériels et mesures de latence. Les résultats locaux ne constituent pas un classement de ces projets.

## Feuille de route R&D

- **v3.9-b** — étudier les défauts de cache Qwen4 et le préremplissage court, expliquer le lookahead nul, mesurer le repack sélectif des experts Q4_K fréquemment utilisés. Explorer les noyaux IQ2/IQ3. Le rapport v3.9 indique que le noyau brut Q4_K est plus lent sur son microtest en cache. Un gain global reste à mesurer.
- **v4.0** — étudier une architecture hybride combinant mémoire GPU, slab RAM et NVMe, avec exécution CPU et GPU. L’Asus 16 Go / 4 Go de VRAM est une cible de qualification. Les performances et le chevauchement restent à mesurer.
- **v1.0 production** — objectif de qualification après essais sur plusieurs disques et machines, reproduction communautaire et examen des anomalies. Cette désignation est une étape de projet envisagée. Elle ne prouve pas qu’une version de production est qualifiée.

## Applications possibles

Une inférence locale sur des ordinateurs existants pourrait servir aux étudiants, petites entreprises et bureaux à connectivité limitée. Pour des cliniques, il faudrait évaluer séparément confidentialité, contrôle d’accès, risques cliniques et conformité avant tout usage. La présence locale des poids ne garantit pas à elle seule la confidentialité des données.

La prolongation de la durée de vie du matériel et la réduction des besoins d’achat de GPU restent des hypothèses. Une évaluation demanderait de mesurer consommation électrique, temps de réponse, usure du stockage et qualité de service sur la durée. Aucun bénéfice environnemental chiffré n’est établi ici.

## Qualification après le comparatif

Le comparatif quatre moteurs montre une génération réussie sur les trois modèles pour SlabStudio sur ce Dell. Le débit moyen LFM2.5 de 25,215 jetons/s est une observation unique. Le résultat ne démontre pas un avantage général à ISA, moteur et paramètres égaux. La comparaison sur le chemin AVX-512 avec Jan et Unsloth reste utile, avec des différences de version et d’intégration.

Les six PDF sont des rapports internes sans revue externe établie. La qualification multi-disques et le test Asus 16 Go / 4 Go VRAM restent à réaliser. Les projets de veille cités plus haut n’ont pas été vérifiés sur le réseau pendant cet audit.
