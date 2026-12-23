# Limites et reproductibilité

## Périmètre observé

- Les mesures proviennent d’un Dell Latitude 5420, i7-1185G7, 32 Go, sans GPU dédié, sous Windows 11. Le moteur a été testé en CPU seul. Aucun résultat Asus 16 Go / GPU 4 Go ou multi-disques D:/E:/F: n’est établi ici.
- Le plafond moteur visé est de 75 %. Le watchdog v39 est configuré à 82 % de RAM et 85 % de commit, par échantillons de 100 ms. Un plafond strict instantané et l’absence totale de swap ne sont pas démontrés.
- Flint Long v3.9 a donné 3,532, 7,250 et 7,123 jetons/s. Le passage lent a davantage attendu les lectures disque. La cause de cette attente n’est pas établie.
- Qwen4 court montre 8,89 jetons/s en préremplissage contre 14,06 stock. Le décodage long atteint 4,578 contre 4,609 stock. Le lookahead reste à zéro dans les essais Qwen4 rapportés, sans cause établie. LFM2.5 court montre un TTFT de 1,561 s contre 0,957 s stock.
- NemoChonk 95B dépasse la RAM physique en taille de fichiers. Aucune référence stock mmap comparable n’est disponible dans ces essais. L’égalité avec un chemin interne ne constitue pas une référence indépendante.
- Le contrôle dense varie de quelques pour cent entre les passages. Les écarts modestes sur un seul essai ne permettent pas de conclure à un gain stable.
- Dans le comparatif LM Studio, le runtime sélectionné est AVX2, tandis que SlabStudio utilise le chemin CPU adapté au matériel AVX-512. Les débits LM Studio sont des estimations client et ceux de SlabStudio proviennent des timings serveur. Le nombre de jetons générés peut différer. Les refus et arrêts ne sont pas des débits nuls.
- Le cache fichiers du système n’est pas purgé dans le protocole step4. Les sessions v3.6, v3.8 et v3.9 ne sont pas toutes comparables directement. Les gains individuels du regroupement gate/up et des autres modifications ne sont pas isolés.
- Les contrôles portent sur des sorties et, selon les essais, des logprobs sélectionnés. Les logits complets ne sont pas comparés. La qualité des réponses n’est pas évaluée par un simple contrôle d’égalité.

## Reproduction Windows 11

Les commandes ci-dessous sont des références pour une session de reproduction autorisée. Les scripts existants peuvent lancer des serveurs et écrire des fichiers de logs. Ne pas les exécuter dans l’arborescence de production. Préparer une copie isolée et adapter les chemins absolus du script avant lancement. Vérifier RAM disponible, espace disque, chemins des GGUF et absence de processus concurrents. Une machine de 16 Go exige une qualification spécifique.

1. Inspecter la branche et les empreintes sans lancer de service.

```powershell
pwsh -NoProfile -Command 'git -C D:/llama.cpp branch --show-current; git -C D:/llama.cpp log --oneline -n 30'
pwsh -NoProfile -Command 'Get-FileHash -Algorithm SHA256 D:/AVX512-Studio/engines/slab-llm-nvme/bin/slabllm-server.exe'
```

2. Comparer le serveur au SHA-256 attendu pour v3.9 CE1991094417C64B9AAC0F7DA756821E52122DEEFD5B8BB2E03EC5E4A6AC22E5. Le rapport indique le commit 9a8ab21. En cas d’écart, ne pas attribuer les résultats historiques au binaire présent.
3. Examiner bench_v39_6models.json, les prompts et les commandes de bras. Les empreintes des binaires ne remplacent pas celles des modèles. Vérifier les fichiers GGUF et tous leurs splits. Ne pas déduire un SHA de modèle absent des sources.
4. Dans une copie de travail isolée dont les chemins et sorties ont été contrôlés, le script historique accepte -OutBase, -RamMax et -CommitMax. Exemple de syntaxe depuis le dossier isolé contenant le script adapté.

```powershell
pwsh -NoProfile -File ./run_v39_6models.ps1 -OutBase ./reproduction_v39 -RamMax 75 -CommitMax 85
```

Le script original contient aussi des chemins absolus pour le binaire et les logs. L’exemple ne suffit donc pas à isoler ses écritures. Un seuil RAM de 75 % peut interrompre un essai. Le plafond interne du moteur et le seuil du watchdog sont distincts. Une exécution nécessite une autorisation de démarrer les serveurs et d’écrire les résultats.

5. Comparer les lignes par modèle, prompt, nombre de jetons et bras. Conserver les essais lents et les refus. Vérifier cleanup_verified, orphans_after et port_free dans les résultats et contrôler les processus de la session. Les ports historiques incluent 8099 et, pour le comparatif, 1234 et 1235. Ne pas arrêter de processus appartenant à une autre session.

## Références

D:/AVX512-Studio/benchmarks/v39/bench_v39_6models.json, bench_v39_complement.json, bench_v39_ref38.json et lmstudio_vs_slabstudio.json. Les seuils et la provenance des timings figurent dans ces fichiers. Le journal D:/AVX512-Studio/PROGRESS_LOG_V35.md décrit le comparatif quatre moteurs. Les résultats Jan et Unsloth cités dans ce journal n’ont pas été recalculés à partir de leurs exports agrégés pour ce dossier.

## Comparatif quatre moteurs

Une seule passe par cellule, sans intervalle de confiance ni warmup séparé. Les résultats SlabStudio et LM Studio sont réutilisés du premier comparatif. Les seuils d’arrêt diffèrent, 82 % RAM / 85 % commit pour SlabStudio, contre 96 % RAM ou 95 % commit pendant plus de 10 s, ou 180 s de chargement pour les autres. Les pics peuvent dépasser le seuil entre deux échantillons de 100 ms.

Jan 0.8.8 pointait vers F:/Jan-data, absent. Le banc a utilisé temporairement le dossier AppData/Roaming/Jan/data, puis restauré les réglages. Aucun des trois GGUF n’était indexé dans Jan. Le banc a créé des liens symboliques vers les originaux. Jan a échoué sur les architectures flint et nemochonk.

Unsloth Desktop 0.1.940-beta était installé avec Vulkan. Le banc a désactivé le GPU avec --device none et --gpu-layers 0. Jan et Unsloth ont chargé ggml-cpu-icelake.dll. LM Studio 0.4.32.0 a utilisé llama.cpp AVX2 2.90.0. Sur LM Studio, ignore_eos n’a pas été envoyé et le prompt court LFM2.5 a produit 23 jetons contre 64 pour SlabStudio. Les nombres de threads et les compteurs ne sont pas harmonisés. Unsloth et Jan ont des versions de moteur différentes de SlabLLM.

Sur Flint, LM Studio a été arrêté à 99,67 % de RAM ; Unsloth a culminé à 99,08 %. Sur NemoChonk, LM Studio a refusé le chargement et Unsloth a atteint 98,23 %. Ces arrêts ne fournissent aucun débit. Les résultats ne sont pas généralisables au-delà de cette configuration. Le détail figure dans CRITICAL_AUDIT_AND_CONSISTENCY.md.
