# Outils, modèles et prompts

## Environnement documenté

Le journal v3.9 décrit Clang/LLVM 23.1.7, 14 DLL CPU et aucun import libomp140 dans les fichiers vérifiés. Le SHA-256 du serveur est CE1991094417C64B9AAC0F7DA756821E52122DEEFD5B8BB2E03EC5E4A6AC22E5. Le rapport local mentionne 22 fichiers vérifiés. Il s’agit d’un état historique du déploiement. Les binaires n’ont pas été revérifiés pendant la rédaction.

Le banc utilise PowerShell 7, notamment run_v39_6models.ps1 et run_lmstudio_vs_slabstudio.ps1 dans D:/AVX512-Studio/benchmarks/v39/. Le premier consigne des mesures dans JSON et CSV. Le test test_raw.ps1 lance aussi une compilation et des exécutables. Voir les précautions de [reproduction](LIMITATIONS_AND_REPRODUCIBILITY.md).

Les outils de journalisation incluent les compteurs de RAM et de commit Windows et les statistiques du moteur. La mémoire système est partagée entre les processus. Les journaux de travail et les handoffs servent à transmettre le contexte entre rôles. Le profil décrit un travail assisté par agents IA à budget déclaré nul. Les noms et versions des modèles d’agents ne sont pas établis par les sources de ce dossier.

## Modèles évalués

La batterie v3.9 couvre Flint, Qwen4, NemoChonk, Qwen3-Coder, Nemotron, LFM2.5 et Qwen3.5-9B Dense. Le nom 6models du fichier principal ne couvre pas toute la liste de lignes, qui inclut aussi le contrôle dense. Les bras stock, v3.8 et repack varient selon le modèle. Les identifiants, empreintes et commandes des bras sont conservés dans le JSON. Les fichiers GGUF et leurs chemins doivent être vérifiés avant reproduction.

## Modèles de prompts

Ces modèles sont des propositions réutilisables. Ils ne sont pas présentés comme les prompts historiques exacts.

### 1. Audit en lecture seule

```text
Inspecte uniquement les fichiers indiqués et les plages fournies.
Ne modifie rien et ne lance aucun service. Masque les secrets.
Pour chaque constat, indique fichier, ligne, preuve et limite.
Sépare observation, hypothèse et point non vérifié.
```

### 2. Benchmark en un script

```text
Prépare un script pour les bras explicitement autorisés.
Paramètre les chemins et une destination neuve. Vérifie les SHA-256.
Fixe prompts, seed, température et nombre de jetons.
Prévois surveillance RAM/commit, arrêt et vérification des orphelins.
Présente le script et attends une validation avant exécution.
```

### 3. Certification bit-exacte

```text
Prépare une comparaison déterministe entre référence et candidat.
Compare octets, identifiants et logprobs sélectionnés si disponibles.
Rapporte le premier écart et max_lp_diff avec le périmètre comparé.
Ne conclus pas sur les logits complets sans les avoir comparés.
Attends l’autorisation avant toute exécution.
```

### 4. Comparatif multi-moteurs

```text
Conçois un protocole séquentiel sur les mêmes GGUF et prompts.
Consigne versions, ISA, paramètres, limites RAM et provenance des timings.
Conserve refus, arrêts et erreurs sans les convertir en débits.
Signale les différences de runtime et les mesures non comparables.
Attends l’autorisation avant de lancer les moteurs.
```

### 5. Contrôle visuel d’un PDF

```text
Inspecte chaque page du PDF fourni sans modifier l’original.
Vérifie lisibilité, débordements, tableaux, répétitions et affirmations sans source.
Liste les problèmes par page avec les éléments observés.
Ne propose aucune métrique nouvelle. Demande validation avant correction.
```

## Livrables finaux

SlabStudio-Portable contient SlabStudio.exe, les moteurs, la configuration et README_PORTABLE.txt. Le comptage local inclut data et logs. Le manifeste SHA256SUMS.txt couvre 23 fichiers vérifiés, dont slabllm-server.exe (CE1991094417C64B9AAC0F7DA756821E52122DEEFD5B8BB2E03EC5E4A6AC22E5). Il ne constitue pas une preuve d’intégrité de tous les fichiers du bundle.

Le comparatif a utilisé LM Studio 0.4.32.0 (CLI 8099d2a), Jan 0.8.8 et Unsloth Desktop 0.1.940-beta (paquet 2026.12.13, llama.cpp b13171-mix-036ab38). Les scripts et JSON de référence se trouvent dans D:/AVX512-Studio/benchmarks/v39/. Les cinq prompts ci-dessus restent des modèles proposés.
