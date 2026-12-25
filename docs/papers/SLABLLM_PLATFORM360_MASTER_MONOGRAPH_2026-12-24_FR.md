# Platform 360° et SlabLLM : streaming MoE conscient du matériel sur portables courants

**Sous-titre :** Monographie de recherche ouverte sur l’inférence 177B mesurée, les limites d’E/S Windows, et la conception en boucle fermée v4.1  
**Identifiant :** SLABLLM-P360-MONO-2026-12-24-FR  
**Auteur :** Malik Belkacemi (MlkBlk-IT), Montreal, Canada  
**Date :** December 24, 2026  
**Édition :** FR  
**Classification :** Open Research Monograph — 0 GPU / $0 Budget

## 1. Page de titre

Cette monographie consigne ce qui a été mesuré sur un Dell Latitude 5420, ce qui a échoué, et ce qui reste une conception. Chaque affirmation quantitative est marquée [MEASURED], [DESIGN / IN-PROGRESS] ou [MODELED].

## 2. Préface

Les modèles Mixture-of-Experts de la classe 177B–763B ne tiennent pas dans la RAM des portables ordinaires. Le problème d’ingénierie est plus étroit qu’un changement de machine. Un ordinateur sans GPU discret, avec une DRAM fixe et un contrôleur de stockage partagé, doit laisser Windows utilisable tout en ne lisant sur disque que les experts actifs.

Le travail rassemblé ici a été fait avec un budget de projet de 0 $. Les machines visées comprennent les portables actuels de 32 Gio et des systèmes plus anciens avec moins de mémoire. L’exigence de conception est de servir des poids GGUF non modifiés sans réécrire une seconde copie de ces poids sur le NVMe. Cette affirmation d’absence d’écriture n’est pas encore appuyée par une mesure de compteur d’écriture matériel sur le chemin 177B.

## 3. Table des matières

1. Page de titre
2. Préface
3. Table des matières
4. Présentation exécutive et synthèse
5. Historique chronologique
6. Explication technique et analyse empirique
7. Moteur SlabLLM v4.1 en boucle fermée et auto-tuner universel
8. Annotations critiques et réserves d’ingénierie
9. Prédictions, directions futures et feuille de route
10. Glossaire technique
11. Ressources, sources vérifiées, mentions et inventaire des 57 fichiers
12. Licence et déclaration de reproductibilité

## 4. Présentation exécutive et synthèse

Platform 360° est la pile locale autour de SlabLLM : SlabStudio, Smart-MCP-Router, Unified-Memory-MCP et les services en boucle locale associés. SlabLLM laisse les tenseurs d’experts sur le stockage et les lit dans un slab RAM borné.

Chiffres clés :

| Élément | Valeur | Marque |
| --- | --- | --- |
| Hôte | Dell Latitude 5420, i7-1185G7, 31,39 Gio, 0 GPU discret | [MEASURED] |
| Chargement à froid Qwen3.8 177B | 8,26 s | [MEASURED] |
| Génération 177B | 1,31–1,42 t/s sur 5/5 passes | [MEASURED] |
| Préremplissage 177B | 2,28–2,90 t/s | [MEASURED] |
| Taux de hit 177B | 46,10 %–57,23 % | [MEASURED] |
| Pic RAM échantillonné | ≤ 74,97 % | [MEASURED] |
| Sonde NVMe 4 handles | 1 258 → 2 630 Mo/s, +109 % | [MEASURED] |
| CPU moyen en télémétrie | 15,60 % | [MEASURED] |
| Latence écriture USB vs NVMe | 72,97 ms vs 0,116 ms, environ 630× | [MEASURED] |
| Gain de débit v4.1 | Pas encore mesuré | [DESIGN / IN-PROGRESS] |
| Plage modélisée 177B v4.0+v4.1 | 1,90–2,35 t/s | [MODELED] |

## 5. Historique chronologique

Le corpus de 24 heures reconstruit la séquence suivante.

- **v3.5 / v3.6-step4.** La couverture du rapport v3.6-step4 consigne un chargement Flint 40B preview 10,2× plus rapide au plafond 80 %, 7,6× à 75 %, et un pic RAM de 99 % à 66 %. [MEASURED], historique.
- **v3.9, 23 décembre.** Noyaux bruts, fusion gate/up, correctifs A–F. Pic RAM de batterie 72,87 %–73,0 %. Décodage Flint court 8,879 t/s. Comparatif quatre moteurs : SlabStudio a généré sur 3/3 modèles ; LM Studio, Jan et Unsloth ont chacun généré sur 1/3. [MEASURED]
- **Abandon 177B, 23 décembre 23:49.** Le watchdog de chargement a arrêté à 95,97 % de RAM. Aucune table de génération. [MEASURED]
- **Plafond Defender.** Une note ultérieure a consigné qu’une exclusion Defender seule laissait le débit NVMe à 1 100–1 121 Mo/s. Le plafond venait de la sérialisation à un seul handle, pas de l’analyse. [MEASURED]
- **Retour arrière du trim statique.** Une expérience de trim a été annulée après un échantillon à 75,26 % de RAM. Les changements de trim n’ont pas été conservés. [MEASURED]
- **v4.0, 24 décembre.** Série officielle 177B : 5/5 PASS, chargement à froid 8,26 s, tg 1,31–1,42 t/s. [MEASURED]
- **Pooling à quatre handles.** Sonde brute 1 258 → 2 630 Mo/s. Le rerun de débit de jetons reste en attente. [MEASURED] pour l’E/S ; l’effet sur le débit de jetons est [DESIGN / IN-PROGRESS].
- **v4.1.** Conception RAM, latence et prélecture en boucle fermée. Aucune table de débit propre pour l’instant. [DESIGN / IN-PROGRESS]

Impasses conservées : l’abandon de chargement 177B du 23 décembre ; l’anomalie Flint long à 3,532 t/s ; Qwen4 encore sous le stock ; les estimations client AVX2 de LM Studio, non comparables aux timings serveur.

## 6. Explication technique et analyse empirique

### 6.1 Plateforme expérimentale et méga-test 177B

[MEASURED] Hôte : Dell Latitude 5420, Intel Core i7-1185G7, 4 cœurs / 8 threads, AVX-512 VNNI, 31,39 Gio de RAM, Kingston NV3 1 To, Windows 11, CPU seul. Modèle : Qwen3.8-Flash-Next, environ 177B, UD-Q4_K_XL, 103,68 Gio, 512 experts / 10 actifs.

La vitesse mémoire n’est pas résolue entre les sources : le rapport v3.9 indique DDR4-3200 ; l’article v4.1 indique DDR4-2667 ; le méga-test 177B n’indique que la capacité.

| Passe | TTFT ms | pp t/s | tg t/s | RAM % | WS Gio | Hit % | NVMe Mo/s | Repack ms | Raw |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 29 794 | 2,32 | 1,35 | 74,97 | 11,99 | 46,10 | 1 120,63 | 0,00 | 0 |
| 2 | 14 113 | 2,35 | 1,35 | 74,95 | 12,05 | 52,31 | 1 120,35 | 0,00 | 0 |
| 3 | 14 921 | 2,84 | 1,33 | 74,71 | 12,43 | 52,10 | 1 112,27 | 0,00 | 0 |
| 4 | 15 255 | 2,90 | 1,42 | 74,09 | 12,69 | 57,23 | 1 102,89 | 0,00 | 0 |
| 5 | 14 193 | 2,28 | 1,31 | 74,87 | 12,70 | 51,86 | 1 099,82 | 0,00 | 0 |

<a href="https://github.com/MlkBlk-IT/SlabLLM/blob/main/charts/chart1_qwen38_177b_5run.png"><img src="charts/chart1_qwen38_177b_5run.png" alt="Chart 1" width="100%" /></a>

Les pics RAM sont des échantillons à 1 seconde. Le delta d’écriture NVMe physique n’a pas été mesuré. La série précède le pooling à quatre handles.

### 6.2 Sérialisation Windows à un seul handle

[MEASURED] La bande passante NVMe observée sur 177B est restée à 1 099,82–1 120,63 Mo/s. Une exclusion Defender seule n’a pas relevé ce plafond. Une sonde ultérieure a mesuré 1 258 Mo/s sur un handle et 2 630 Mo/s avec le pooling à quatre handles, +109 %. IoRing reste optionnel. Il s’agit d’un débit brut, pas de jetons par seconde.

<a href="https://github.com/MlkBlk-IT/SlabLLM/blob/main/charts/chart2_nvme_4handle.png"><img src="charts/chart2_nvme_4handle.png" alt="Chart 2" width="100%" /></a>

### 6.3 Télémétrie multi-bus en charge

[MEASURED] Fenêtre : 30 échantillons sur 58,48 s pendant un téléchargement et une copie externe concurrents.

| Compteur | Valeur |
| --- | --- |
| CPU moyen / pic | 15,60 % / 29,50 % |
| DPC + interruption | 0,84 % + 0,62 % |
| Mémoire disponible | 16 965–17 602 Mio |
| Standby Normal / Core | 16,53 Gio / 75 Mio |
| Pages modifiées | 102 Mio en moyenne / 242 Mio au pic |
| Pages Input/s | 4 681 en moyenne / 12 070 au pic |
| Latence lecture / écriture NVMe | 0,315 ms / 0,116 ms |
| Latence lecture USB | 2,804 ms |
| Latence écriture USB | 72,97 ms en moyenne / 88,06 ms p95 |

La table de télémétrie n’enregistre pas de compteur de mémoire Active. Le graphique 3 ne trace donc que les compteurs standby et modified consignés. 75 Mio = 0,073 Gio ; 102 Mio = 0,100 Gio.

<a href="https://github.com/MlkBlk-IT/SlabLLM/blob/main/charts/chart3_latency_ram.png"><img src="charts/chart3_latency_ram.png" alt="Chart 3" width="100%" /></a>

C: et D: partagent un contrôleur NVMe. Pendant la même classe de charge, un chemin de téléchargement est passé de 130 Mo/s à 13,9 Mo/s, et un chemin de copie USB de 32,3 Mo/s à 17,8 Mo/s après saturation du cache SLC. Une ETA statique ne suit pas ce changement.

### 6.4 Écosystème Platform 360°

| Composant | État consigné | Marque |
| --- | --- | --- |
| SlabStudio v6.4.0 | Nommé dans le README et le changelog du 24 décembre | Documenté |
| SHA256SUMS portable | 1 075 lignes non vides comptées ; re-hash fichier par fichier non relancé ici | Comptage [MEASURED] |
| Smart-MCP-Router v3.4.0 | README et changelog du 24 décembre ; tableau de bord sur 8788 | Documenté |
| Unified-Memory-MCP | Le README consigne 101/101 de sync Qdrant, rappel p50 1,18–1,21 ms | Documenté dans le README |
| LoFT / LOFT_micro | Aucun markdown ni PDF dans la fenêtre de 24 heures | Aucune métrique 24 h |
| Économie de schéma 98,6 % | Affirmation du profil ; non recalculée ici | NON VÉRIFIÉ |
| Sync Qdrant 172=172 | Affirmation du profil ; le README Unified-Memory dit 101/101 | NON VÉRIFIÉ |

Ports en boucle locale consignés dans les fichiers publics locaux : 1235 inférence, 8767 Unified-Memory, 8788 Smart-MCP-Router, 8787 délégué hub optionnel désactivé, 16333 Qdrant, 20128 OmniRoute. Aucune sonde de port live n’a été lancée pour cette monographie.

## 7. Moteur SlabLLM v4.1 en boucle fermée et auto-tuner universel

[DESIGN / IN-PROGRESS]

- Contrôleur RAM élastique conscient du standby : ne pas compter deux fois les pages standby, ne pas purger le cache du système, réserver max(512 Mio, 5 % de la RAM), céder quand Pages Input/s dépasse 2 000.
- Contrôleur de latence QPC p50/p95 en boucle fermée et micro-sonde de démarrage 32 × 4 Kio. Paliers : sous 1,5 ms, 1,5–10 ms, au-dessus de 10 ms. C: et D: traités comme un seul contrôleur. Les flux froids utilisent FILE_FLAG_NO_BUFFERING.
- Recouvrement calcul CPU et DMA PCIe, prélecture N+1 prédite par la route, fenêtre Engram paresseuse DeepSeek-V4.1-Flash 763B.
- Compagnon SlabStudio hardware_probe et tuning_policy pour hôtes de 4 à 32+ Gio. Spécifié, non mesuré dans ce corpus.

## 8. Annotations critiques et réserves d’ingénierie

> **Annotation — borne d’Amdahl.** Le débit de jetons reste limité par les miss d’experts, le trafic DDR4 et le routage. Un gain de lecture brute de +109 % n’implique pas un gain de +109 % en jetons par seconde.

> **Annotation — affirmations runtime non vérifiées.** Cette monographie ne traite pas « v4.1 compilé avec 0 warning » comme un résultat vérifié. Aucun journal de compilation pour cette affirmation n’était présent dans la documentation SlabLLM autorisée utilisée ici. Le smoke et le banc MoE live après les contrôles v4.1 restent en attente.

> **Annotation — pagination partagée C:/D:.** C: et D: partagent un contrôleur NVMe. Pages Input/s à 4 681 en moyenne et 12 070 au pic montrent que l’hôte prenait déjà des fautes dures pendant la fenêtre de télémétrie. Une politique RAM qui ignore ce compteur peut convertir la pression de cache en latence disque.

> **Annotation — limites d’échantillon.** Une machine, une quantification, cinq passes, échantillons RAM à 1 seconde. Aucune reproduction indépendante n’est consignée.

## 9. Prédictions, directions futures et feuille de route

<a href="https://github.com/MlkBlk-IT/SlabLLM/blob/main/charts/chart4_amdahl_envelope.png"><img src="charts/chart4_amdahl_envelope.png" alt="Chart 4" width="100%" /></a>

| Cible | Valeur | Marque |
| --- | --- | --- |
| Baseline 177B mesurée | 1,31–1,42 t/s | [MEASURED] |
| Plage 177B v4.0+v4.1 | 1,90–2,35 t/s | [MODELED] |
| Plafond 177B sur cet hôte | ~2,40–2,65 t/s | [MODELED] |
| Premier démarrage DeepSeek 763B | 0,45–0,85 t/s | [MODELED] |

colibri, slotstream et neutron42-jp sont nommés seulement comme contexte matériel. Le corpus ne contient aucune mesure de débit vérifiée pour ces projets ; le graphique 4 ne trace donc pas de barres de référence inventées.

Feuille de route :

1. Banc 177B propre après que le volume modèle soit inactif, avec lectures à quatre handles et contrôles v4.1.
2. Premier démarrage DeepSeek-V4.1-Flash 763B sur disque inactif.
3. Implémentation et mesure de l’auto-tuner SlabStudio sur hôtes de 4 à 32+ Gio.
4. Validation sur portable ancien de 4–8 Gio. Non mesurée dans ce corpus.
5. Mesure du delta d’écriture NVMe physique avant de généraliser une affirmation de zéro écriture.

## 10. Glossaire technique

| Terme | Définition |
| --- | --- |
| MoE | Mixture-of-Experts : seul un sous-ensemble des poids d’experts sert chaque jeton. |
| Engram | Jeu de paramètres auxiliaires DeepSeek-V4.1 ; le chiffre 763B cité ici est 552B MoE + 196B Engram. |
| XPF | Soumissions de prélecture d’experts consignées dans la table 177B. |
| Lookahead | Lectures d’experts spéculatives émises avant la demande ; comptées par passe dans le méga-test. |
| QPC | QueryPerformanceCounter, horloge Windows haute résolution utilisée pour les échantillons de latence. |
| DPC/IRQ | Deferred procedure call et temps d’interruption ; compteurs de surcoût noyau. |
| Standby Cache | Pages de cache fichier récupérables. Ce n’est pas de la RAM anonyme libre. |
| Modified Page List | Pages sales en attente d’écriture. |
| Pages Input/s | Taux de pages dures lues ; capteur de pression de demande mémoire servie par le disque. |
| FILE_FLAG_NO_BUFFERING | Drapeau d’ouverture Windows qui contourne le cache fichier pour des lectures directes alignées. |
| VirtualLock | Épingle une plage RAM pour que le système ne la pagine pas. |
| IoRing | API Windows de file d’E/S ; optionnelle dans le chemin SlabLLM actuel. |
| SLC Cache | Cache d’écriture rapide de certains SSD ; le débit baisse après remplissage. |
| UAS/xHCI | USB Attached SCSI via le contrôleur hôte USB. |
| Loi d’Amdahl | L’accélération est limitée par la fraction du travail qui n’est pas améliorée. |

## 11. Ressources, sources vérifiées, mentions et inventaire des 57 fichiers

URL vérifiée présente dans la documentation SlabLLM locale : https://github.com/MlkBlk-IT/SlabLLM et https://github.com/MlkBlk-IT.

Le corpus de 24 heures nomme colibri, slotstream, neutron42-jp, Unsloth, Qwen3.8-Flash-Next et DeepSeek-V4.1-Flash. Il n’enregistre pas d’URL publiques vérifiées pour ces projets externes. Cette monographie cite donc seulement les noms.

Remerciements : auteurs de llama.cpp / ggml ; moteurs de bureau utilisés dans le comparatif du 23 décembre ; composants open source locaux nommés ci-dessus.

Fenêtre d’inventaire : depuis 2026-12-23 03:45. Les chemins sont relatifs à l’espace de travail.

| Origine | Chemin | Horodatage | SHA-256 | Statut |
| --- | --- | --- | --- | --- |
| unknown | AVX512-Studio/docs/reports/SlabLLM_Technical_Report_v3.6-step4_EN.pdf | 2026-12-23 05:51:40 | 4be1393a6820a6d17b2a78d68af1652d00c31b47c81d92ac3ef0b69a84e2b96f | Merged |
| unknown | AVX512-Studio/docs/reports/SlabLLM_Technical_Report_v3.6-step4_FR.pdf | 2026-12-23 05:51:40 | e3a5a0ed52f69308b5652d38b69aaa92b1e9768a97292febf1359ed771d50637 | Excluded-duplicate |
| unknown | AVX512-Studio/docs/reports/backup_v36_step4/SlabLLM_Technical_Report_v3.6-step4_EN.pdf | 2026-12-23 05:51:40 | 4be1393a6820a6d17b2a78d68af1652d00c31b47c81d92ac3ef0b69a84e2b96f | Excluded-duplicate |
| unknown | AVX512-Studio/docs/reports/backup_v36_step4/SlabLLM_Technical_Report_v3.6-step4_FR.pdf | 2026-12-23 05:51:40 | e3a5a0ed52f69308b5652d38b69aaa92b1e9768a97292febf1359ed771d50637 | Excluded-duplicate |
| unknown | AVX512-Studio/benchmarks/v39/WAKEUP_REPORT_V39.md | 2026-12-23 13:10:10 | 2e9e28296696f851b41a26aaf2fa3e2c0c202035df5d253defe6c71dd7a360d2 | Merged |
| unknown | AVX512-Studio/docs/reports/SlabLLM_Technical_Report_v3.9_EN.pdf | 2026-12-23 13:33:04 | 3c267c3256dd78d7947c4d6d096fccc2ad63c6f8d28eee70dea895c1503cdaf7 | Merged |
| unknown | AVX512-Studio/docs/reports/SlabLLM_Technical_Report_v3.9_FR.pdf | 2026-12-23 13:33:04 | f9c88efbbb25c5a34932f3a88c21116f6fa8c23d12d9cf6f0b70e269a6621ae3 | Excluded-duplicate |
| unknown | SlabLLM/docs/reports/SlabLLM_Technical_Report_v3.9_EN.pdf | 2026-12-23 13:33:04 | 3c267c3256dd78d7947c4d6d096fccc2ad63c6f8d28eee70dea895c1503cdaf7 | Excluded-duplicate |
| unknown | SlabLLM/docs/reports/SlabLLM_Technical_Report_v3.9_FR.pdf | 2026-12-23 13:33:04 | f9c88efbbb25c5a34932f3a88c21116f6fa8c23d12d9cf6f0b70e269a6621ae3 | Excluded-duplicate |
| unknown | AVX512-Studio/docs/reports/LMStudio_vs_SlabStudio_v3.9_EN.md | 2026-12-23 16:22:02 | 862036498a68f6105d0ee0bf225478c076c2cde0a5c8d2096e0c3fbdc1cf77a9 | Merged |
| unknown | AVX512-Studio/docs/reports/LMStudio_vs_SlabStudio_v3.9_FR.md | 2026-12-23 16:21:48 | f10224a76a8f30cf9ed237308b856624b381ff8ffca8e77d126c5df422b5c435 | Excluded-duplicate |
| unknown | AVX512-Studio/docs/reports/LMStudio_vs_SlabStudio_v3.9_EN.pdf | 2026-12-23 16:36:11 | d6bf823b015b259657835cef4c196c20651fe8345531c59451abc039636e81c9 | Excluded-duplicate |
| unknown | AVX512-Studio/docs/reports/LMStudio_vs_SlabStudio_v3.9_FR.pdf | 2026-12-23 16:36:10 | 0ce9923af888bba3fb1ea60680a2d7c1e674c838fb0aea93cff4d052af7e3923 | Excluded-duplicate |
| unknown | SlabLLM/docs/reports/LMStudio_vs_SlabStudio_v3.9_EN.pdf | 2026-12-23 16:36:11 | d6bf823b015b259657835cef4c196c20651fe8345531c59451abc039636e81c9 | Excluded-duplicate |
| unknown | SlabLLM/docs/reports/LMStudio_vs_SlabStudio_v3.9_FR.pdf | 2026-12-23 16:36:10 | 0ce9923af888bba3fb1ea60680a2d7c1e674c838fb0aea93cff4d052af7e3923 | Excluded-duplicate |
| unknown | AVX512-Studio/docs/reports/Desktop_4Engines_Comparison_v3.9_EN.pdf | 2026-12-23 17:10:01 | a30f00dfc051808305ef54e8ec92f5210d8b985dbdc16c090817f652c2ed6509 | Merged |
| unknown | AVX512-Studio/docs/reports/Desktop_4Engines_Comparison_v3.9_FR.pdf | 2026-12-23 17:10:00 | 58c5a3800819dd9015caaa89f932ab14f42e8d44c04680e1b60bb220a967665b | Excluded-duplicate |
| unknown | SlabLLM/docs/reports/Desktop_4Engines_Comparison_v3.9_EN.pdf | 2026-12-23 17:10:01 | a30f00dfc051808305ef54e8ec92f5210d8b985dbdc16c090817f652c2ed6509 | Excluded-duplicate |
| unknown | SlabLLM/docs/reports/Desktop_4Engines_Comparison_v3.9_FR.pdf | 2026-12-23 17:10:00 | 58c5a3800819dd9015caaa89f932ab14f42e8d44c04680e1b60bb220a967665b | Excluded-duplicate |
| unknown | AVX512-Studio/HANDOFF_V39_SESSION.md | 2026-12-23 17:19:57 | 512a28e8eef17ce0e958e5a515e4ff7da3397d5b92c79b25b9b4e64b1538e865 | Merged |
| GPT | SlabLLM/docs/open-research/COVER_LETTER_RESEARCH_LABS_EN.md | 2026-12-23 17:21:13 | 093f04dc6c8b992f04a03cda805c8f404f3f4b180e43e7c80326f60574e6a724 | Merged |
| GPT | SlabLLM/docs/open-research/COVER_LETTER_RESEARCH_LABS_FR.md | 2026-12-23 17:21:15 | a83a69b3706ec019ece8605e315495c8ca822631722d9b42839eb3d8b931c911 | Excluded-duplicate |
| GPT | SlabLLM/docs/open-research/INDEX.md | 2026-12-23 17:21:16 | b674d04553ecae5b07dc5c31c85240f5f12efb42a479b4c0150c327e4b4c5ab0 | Merged |
| GPT | SlabLLM/docs/open-research/LIMITATIONS_AND_REPRODUCIBILITY.md | 2026-12-23 17:21:19 | 3af88f247f90e4f6c958825ed4cee136dd9667a0c684ea549273e63e1f911b44 | Merged |
| GPT | SlabLLM/docs/open-research/METHODOLOGY.md | 2026-12-23 17:21:22 | 7dbd4c596c6747068621488119b47b535910d653715031a7b1542d52cb0ba004 | Merged |
| GPT | SlabLLM/docs/open-research/README_LINK_SNIPPET.md | 2026-12-23 17:21:23 | 459ea31e4d270ab727714e16526ff8791cc46124773cbf9339a242daf3fc02e8 | Excluded-non-report |
| GPT | SlabLLM/docs/open-research/RESEARCH_PROJECTIONS_AND_APPLICATIONS.md | 2026-12-23 17:21:25 | b1760a1e2fa2097d8f8cbbbd294d7328dfb548d3183a65a716ac7820d82ca1a3 | Merged |
| GPT | SlabLLM/docs/open-research/TOOLS_MODELS_AND_PROMPTS.md | 2026-12-23 17:21:27 | 13c7fe3c75718f3d0ae65e9c03c458272009c23468836717d4dbdb671e2b5551 | Merged |
| GPT | SlabLLM/docs/open-research/CRITICAL_AUDIT_AND_CONSISTENCY.md | 2026-12-23 17:21:30 | 3df17af77126483c084f3ee4cbb64b553ac26dff7e96a0ee8f5deefab090d997 | Merged |
| unknown | SlabLLM/README.fr.md | 2026-12-23 17:58:25 | 3d415e826152c156284a50dbd3b7ec7d57d233e97e9992c9044612d803eb8305 | Excluded-duplicate |
| unknown | MlkBlk-IT-Profile/SVG_REVIEW_LOCAL.md | 2026-12-23 17:59:16 | 9dee5dce7bcb04a716b840a173b70fb6215459661fa4c02fa465b0886a0277f6 | Excluded-non-report |
| unknown | MlkBlk-IT-Profile/README.fr.md | 2026-12-23 18:16:09 | e42a0c9ab83b606c04f410a1258e94d625c65a7bd8406b6507d41e77c0d6ebed | Excluded-duplicate |
| unknown | AVX512-Studio/docs/reports/Desktop_4Engines_Comparison_v3.9_EN.md | 2026-12-23 22:29:23 | b5edd1f6a3da9afc75e2ae1c069024dd254bbe104ebae4d9a302e15120c56d3c | Merged |
| unknown | GitHub-Prep/AVX512-Studio-Public/docs/reports/Desktop_4Engines_Comparison_v3.9_EN.md | 2026-12-23 22:29:23 | b5edd1f6a3da9afc75e2ae1c069024dd254bbe104ebae4d9a302e15120c56d3c | Excluded-duplicate |
| unknown | AVX512-Studio/docs/reports/Desktop_4Engines_Comparison_v3.9_FR.md | 2026-12-23 22:29:29 | 710a91bf5c63c83a8d5bc5367e4a4e01881c368a35aa92d5b176035b9a8701ce | Excluded-duplicate |
| unknown | AVX512-Studio/PROGRESS_LOG_V35.md | 2026-12-23 22:29:38 | 9c5ba443ef96b93d93fe5db8247fe8e2209680af699faae90ac63059a1afe19f | Merged |
| unknown | SlabLLM/docs/reports/QWEN38_177B_MEGATEST_2026-12-23.md | 2026-12-23 23:49:45 | 4b337cc4329d05b917d5b42760c4f9e0845aae041814809aa3417cf09f519565 | Merged |
| unknown | SlabLLM/docs/reports/QWEN38_177B_MEGATEST_2026-12-24.md | 2026-12-24 00:45:52 | 2a4e336e0cb7096276aa02d38ef4c6b34ba7272a3746830fa2e7f732df4cd6cc | Merged |
| unknown | GitHub-Prep/AVX512-Studio-Public/docs/reports/QWEN38_177B_MEGATEST_2026-12-24.md | 2026-12-24 00:45:52 | 2a4e336e0cb7096276aa02d38ef4c6b34ba7272a3746830fa2e7f732df4cd6cc | Excluded-duplicate |
| unknown | SlabLLM/docs/reports/QWEN38_177B_MEGATEST_2026-12-24.pdf | 2026-12-24 00:45:52 | 3dabd34dc167d9ab0f7b7ec47853dc34b8445e4976f542aee00086a333fa289a | Excluded-duplicate |
| unknown | AVX512-Studio/CHANGELOG.md | 2026-12-24 01:06:30 | b062172c39fed093cb3a8f24b46065ced35cc85beb12c02f33111d5078d3d91a | Merged |
| unknown | AVX512-Studio/README.md | 2026-12-24 01:06:30 | df5bbdef904a8f30a63a4e0fea650353a90635774067f521380b7bf6397df1b3 | Merged |
| unknown | SlabLLM/README.md | 2026-12-24 01:23:58 | 20c26018182d53f7d17df76ca9a9def798a2996d5bdde86f2d49f6f2093ded47 | Merged |
| unknown | SlabLLM/CHANGELOG.md | 2026-12-24 01:23:58 | e46b293c1513951d11e38ec2fcfb60ef4f448a281b70df22b4f49053749aec63 | Merged |
| unknown | Unified-Memory-MCP/README.md | 2026-12-24 01:45:12 | d78372c53709c71e448aca5a686361ab055d353c43e4d9bccb531d0630797919 | Merged |
| unknown | Unified-Memory-MCP/README.fr.md | 2026-12-24 01:46:15 | 68b84833dd79d61507c04cf2e48c2d598fa381d7aa02466b530c17df7d2b6308 | Excluded-duplicate |
| unknown | Smart-MCP-Router/CHANGELOG.md | 2026-12-24 01:46:31 | 4fdd068232626ac3779b091ffa1c03e4dbf67cf91208b57c423b7a5d10cd4f96 | Merged |
| unknown | Smart-MCP-Router/README.fr.md | 2026-12-24 01:46:31 | a90db5a0f507619b05d56ed5b163b2d78b923eae379f19200e4479d50cfcf6e0 | Excluded-duplicate |
| unknown | Smart-MCP-Router/README.md | 2026-12-24 01:46:31 | 77783605e88bb12e382d6a09e6a5ce7acb29b9902208de96e6d7f435217ab267 | Merged |
| unknown | GitHub-Prep/AVX512-Studio-Public/README.md | 2026-12-24 02:14:22 | e221cdb8cc836c10fecc5032b0aa05ebc5c5167cb7aa51f3b29c7fd49c0a4720 | Merged |
| unknown | GitHub-Prep/AVX512-Studio-Public/CHANGELOG.md | 2026-12-24 02:14:22 | 0e32065df25514d44adedd7b4818cbb23e23f2d58cabc9a39e3250c693133eff | Excluded-duplicate |
| unknown | MlkBlk-IT-Profile/README.md | 2026-12-24 02:15:03 | 96de7ca4734910fb0a8b18c4ed29510934c3a877fad4df461ada17bbe3787421 | Merged |
| unknown | GitHub-Prep/AVX512-Studio-Public/README.fr.md | 2026-12-24 02:15:43 | ca4b12a9ae25a66fcce18352b84cf169638863dcfc5966bd33f783fb08d6f234 | Excluded-duplicate |
| unknown | SlabLLM/docs/papers/SLABLLM_V41_HARDWARE_AWARE_MOE_STREAMING_2026-12-24.md | 2026-12-24 03:36:56 | bc6b3e0e29127e2e342aef582345f9d51604e4c6cb0ace3a55032986ab25692f | Merged |
| unknown | SlabLLM/docs/papers/SLABLLM_V41_HARDWARE_AWARE_MOE_STREAMING_2026-12-24.pdf | 2026-12-24 03:38:17 | 004d802f943271df20be71fe2c0cdb0c3a445cb3af1301bb2bdf06b287e2c403 | Excluded-duplicate |
| unknown | SlabLLM/docs/papers/SLABLLM_PLATFORM360_MASTER_DOSSIER_2026-12-24.md | 2026-12-24 03:43:34 | c54e8e612b356897a29697678a29baa43866bcc88ec586cea8bbb61850caeff3 | Excluded-non-report |
| unknown | SlabLLM/docs/papers/SLABLLM_PLATFORM360_MASTER_DOSSIER_2026-12-24.pdf | 2026-12-24 03:43:38 | 70e9af60a90576ac35f538848de4daae5019a17d85f06aab037af6debf14f92f | Excluded-non-report |

## 12. Licence et déclaration de reproductibilité

Le code SlabLLM est publié sous licence MIT, comme déclaré dans le rapport technique v3.9. Le texte de cette monographie est publié sous Creative Commons Attribution 4.0 International (CC BY 4.0). llama.cpp / ggml restent sous leur propre licence MIT. Les poids des modèles conservent leurs licences d’origine.

Liste de reproductibilité :

- Consigner l’hôte, le CPU, la capacité et la vitesse RAM, le stockage, la présence de GPU et le système.
- Consigner le nom de fichier du modèle, la quantification, la taille et les empreintes des splits.
- Consigner le chargement à froid, le TTFT, le débit de prompt, le débit de génération, le taux de hit, le pic RAM échantillonné et le working set.
- Consigner le temps de repack et le compteur raw-compute.
- Séparer les Mo/s bruts de la latence de complétion.
- Journaliser la mémoire disponible, la taille standby, les pages modifiées et Pages Input/s.
- Conserver les passes échouées, y compris l’abandon 177B du 23 décembre.
- Ne pas convertir un arrêt watchdog en débit nul.
- Publier le SHA-256 des rapports et du binaire moteur utilisé.
- La reproduction indépendante sur une seconde machine reste en suspens.
