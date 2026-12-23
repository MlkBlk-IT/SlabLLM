# Méthodologie d’ingénierie

## Principe

Chaque affirmation technique doit être rattachée à un artefact et à un protocole. Les journaux distinguent observation, hypothèse et correction. Les agents assistent l’auteur, qui fixe les contraintes et décide des changements. La séparation des rôles décrit une pratique de travail. Les fichiers de résultats ne démontrent pas à eux seuls l’indépendance de chaque agent.

## Organisation

- Architecte — définit l’hypothèse, les invariants, les références et les critères d’arrêt.
- Builder — modifie les fichiers attribués, avec un seul écrivain par fichier. Préserve une sauvegarde horodatée avant modification.
- Auditeur — relit indépendamment en lecture seule les différences et les résultats, puis signale les écarts. Le propriétaire du fichier effectue les corrections.
- Avant intégration, comparer les sorties à une référence adaptée et vérifier les processus et ports après arrêt. Conserver les essais interrompus et les anomalies.

## Protocole et garde-fous

Le banc v39 consigne température 0, top_k 1, seed 42, streaming et 64 jetons par passe principale. Le watchdog échantillonne toutes les 100 ms, avec seuils de 82 % de RAM et 85 % de commit. La configuration moteur vise un plafond de 75 %. Ces seuils de surveillance ne garantissent pas l’absence de pic entre deux échantillons. Dans la batterie, cleanup_verified=true et les champs des bras documentent le nettoyage. Les valeurs de RAM ne constituent pas une mesure de pagination.

Les contrôles ciblés comparent octets, identifiants et logprobs sélectionnés selon le test. max_lp_diff=0 décrit les logprobs comparés, sans comparaison de tous les logits. raw_computes=0 est un compteur rapporté par la batterie, sans preuve que tous les modèles utilisent le noyau brut.

## Deux rythmes

Les essais courts servent à isoler une régression et à réduire le coût d’itération. La qualification finale envisagée comprend des essais multi-disques D:/E:/F: et sur un Asus 16 Go / GPU 4 Go. Ces essais supplémentaires restent à réaliser. La batterie locale a été exécutée sur le Dell 32 Go en CPU seul.

La rotation couvre Flint, NemoChonk, Qwen4, LFM2.5, Qwen3-Coder, Nemotron et Qwen3.5 Dense dans la batterie v39. Les noms et quantifications doivent être vérifiés dans le plan de chaque bras avant comparaison. Qwen4 utilise ici UD-IQ2_M et Flint Q4_K_M.

## Études de cas

### Divergence silencieuse de step4

Les sorties step4 NemoChonk avaient des MD5 différents de la référence comparée dans le journal v3.8. Une empreinte différente a motivé un contrôle ciblé. La comparaison n’établissait ni une cause unique ni une égalité stock pour NemoChonk. Voir bench_v38_validation.json et verify_v38_bitexact.json.

### Flint Long et experts bruts

Le contrôle v3.8 Flint Long a constaté une différence d’octets à l’index 16 contre stock. Le journal v3.9 rapporte ensuite une égalité de sortie avec stock pour Flint Long et une égalité des logprobs sélectionnés sur les contrôles cités. Les changements A–F et les chemins de calcul ont évolué ensemble. L’effet causal d’un seul mécanisme n’est pas isolé.

### Collision de clé de hachage Qwen4

Le journal attribue les longues chaînes de recherche au hash ne conservant que l’index d’expert. Le correctif F modifie la clé. Le rapport cite un déficit de décodage d’environ 27 % dans une session v3.8 antérieure. En v3.9, les déficits contre stock sont de 5,4 % sur le prompt court et 0,7 % sur le long. Les protocoles intersessions limitent l’attribution du gain au seul correctif.

### Contrôle du PDF

L’auteur signale un incident de génération de PDF à contenu artificiel. Le journal documente une inspection visuelle des dix pages du comparatif quatre moteurs et des empreintes SHA-256 des PDF. Il ne décrit pas précisément l’incident initial ni sa correction. L’inspection visuelle est documentée, la chaîne complète de correction reste à établir.

## Sources locales

- D:/AVX512-Studio/PROGRESS_LOG_V35.md, sections v3.6 à v3.9 et comparatif quatre moteurs.
- D:/AVX512-Studio/benchmarks/v39/WAKEUP_REPORT_V39.md et JSON v39.
- D:/AVX512-Studio/benchmarks/v38/bench_v38_validation.json et verify_v38_bitexact.json.
- D:/AVX512-Studio/benchmarks/v36/baseline_step4_multimodel.json et bench_step4_3ctx_moe.json.
- D:/SlabLLM/CHANGELOG.md et README.md. Branche locale constatée slabllm-v39, dernier commit du journal Git 9a8ab21.

## Comparatif final

Le fichier bench_4engines_aggregated.json rassemble les deux sessions. Les bras SlabStudio et LM Studio proviennent de lmstudio_vs_slabstudio.json ; Jan et Unsloth proviennent de jan_unsloth_bench.json. Les mêmes fichiers GGUF ont été utilisés, séquentiellement. Une passe par cellule ne mesure pas la variabilité. Les débits LM Studio sont estimés côté client.

La finition R est rapportée à 32 160 comparaisons par type, avec zéro différence, sur les variantes icelake, skylakex et haswell. Q2_K n’est pas repacké sur haswell. Ce test unitaire ne certifie pas toutes les sorties de bout en bout. Le rapport indique 0,000000 sur les logprobs sélectionnés des essais concernés. Flint Long v3.9 a une égalité MD5, sans comparaison des logprobs sur ces passages.

Le maximum des lignes de la batterie principale est 72,9792 %, soit 73,0 % à une décimale. Les README indiquent 72,9 %. Le comparatif quatre moteurs a un autre périmètre, avec 71,64 % au maximum pour SlabStudio.
