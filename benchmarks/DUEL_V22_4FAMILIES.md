# Duel SlabLLM v2.2 vs `llama.cpp` base — 4 Familles / 4 Architectures

- **Date**: `2026-12-22 15:42–15:44`
- **Hôte**: Dell Latitude 5420 · Intel Core i7-1185G7 (4C/8T, AVX-512 VNNI) · 31.39 GiB DDR4-3200 · Kingston SNV3S1000G NVMe · Windows 11
- **Binaires**:
  - `llama.cpp base`: `D:\AVX512-Studio\engine\llama-server.exe`
  - `SlabLLM v2.2`: `D:\AVX512-Studio\engines\slab-llm-nvme\bin\slabllm-server.exe` (Tideway Q16 + active-layer protection + hits-first 2-pass + `--spec-type ngram-map-k`)
- **Protocole commun**: `-c 2048 -t 4 -tb 4 -b 512 -ub 256 -np 1`, `temperature=0.0`, `max_tokens=48`, prompt identique (`"En deux phrases courtes et precises, explique pourquoi le ciel est bleu."`)
- **Données brutes**: `D:\SlabLLM\benchmarks\duel_v22_4families.json`
- **Graphique SVG**: `D:\SlabLLM\benchmarks\duel_v22_charts.svg`

---

## 1. Tableau comparatif complet

| Modèle | Famille / Architecture | Taille | Moteur | Load (s) | Pic RAM (GiB / %) | Prefill (t/s) | Decode (t/s) | Wall (s) | Cache Hit % | Prefetch hits | NVMe lu / BW |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Foundation-Sec-8B** | Cisco / Llama **Dense (8B)** | 4.58 GB | `llama.cpp base` | **6.91** | 19.55 G (62.3%) | **36.62** | **6.43** | **16.57** | — | — | — |
| Foundation-Sec-8B | Cisco / Llama Dense (8B) | 4.58 GB | `SlabLLM v2.2` (`slab=0`) | 7.18 | **18.53 G (59.0%)** | 25.36 | 4.81 | 23.15 | OFF | 0 | 0 |
| **LFM2.5-24B-A2B** | Liquid AI / **Hybrid Conv+MoE** | 14.30 GB | `llama.cpp base` | 15.32 | 30.22 G (**96.3%!**) | **6.01** | **11.06** | **8.60** | — | — | — |
| LFM2.5-24B-A2B | Liquid AI / Hybrid Conv+MoE | 14.30 GB | `SlabLLM v2.2` (`slab=4GB`) | **4.43 (3.5×)** | **15.07 G (48.0%)** | 5.64 | 3.41 | 18.40 | 39.2% | 15,141 | 31.4 GB / 780 MB/s |
| **Gemma-4-26B-A4B** | Google / **Gemma4 MoE** | 15.36 GB | `llama.cpp base` | 23.42 | 31.04 G (**98.9%!**) | 3.56 | **4.73** | **18.66** | — | — | — |
| Gemma-4-26B-A4B | Google / Gemma4 MoE | 15.36 GB | `SlabLLM v2.2` (`slab=4GB`) | **7.14 (3.3×)** | **15.88 G (50.6%)** | **6.55 (+84%)** | 2.62 | 22.71 | 47.7% | 13,918 | 26.4 GB / 412 MB/s |
| **Qwen4-35B-A3B** | Alibaba / **Qwen4exp 2-shard MoE** | 24.79 GB | `llama.cpp base` | 11.44 | 16.98 G (54.1%)* | **15.52** | **8.10** | **8.25** | — | — | — |
| Qwen4-35B-A3B | Alibaba / Qwen4exp 2-shard MoE | 24.79 GB | `SlabLLM v2.2` (`slab=4GB`) | **5.36 (2.1×)** | **15.61 G (49.7%)** | 5.34 | 4.96 | 16.60 | **73.1%** | 11,963 | 6.4 GB / 170 MB/s |

> \*Sur `Qwen4-35B-A3B` (24.79 GB), `llama.cpp base` laisse les pages froides hors du working set actif sous Windows mmap (donc RAM mesurée à 54.1% sur 48 tokens courts). Sur `LFM2.5` (14.3 GB) et `Gemma-4` (15.4 GB), il sature la RAM physique à **96.3%** et **98.9%** (~350 Mo avant OOM).

---

## 2. Analyse honnête — Qui gagne quoi ?

### Là où `SlabLLM v2.2` écrase `llama.cpp base`
1. **Temps de chargement** : **2.1× à 3.5× plus rapide** sur les 3 MoE (`4.43s` vs `15.32s`, `7.14s` vs `23.42s`, `5.36s` vs `11.44s`).
2. **Sécurité RAM absolue** : tient les 3 MoE (14.3–24.8 GB) entre **48.0% et 50.6%** de RAM système (**−15.15 GB** sur LFM2.5 et **−15.16 GB** sur Gemma-4). `llama.cpp base` frôle le crash PC sur LFM2.5 (96.3%) et Gemma-4 (98.9%).
3. **Prefill Gemma-4** : **+84%** (`6.55` vs `3.56 t/s`) grâce à Tideway Q16.

### Là où `llama.cpp base` gagne encore (et pourquoi)
1. **Vitesse Decode (`tg`)** : `llama.cpp base` gagne sur les 4 modèles (`11.06` vs `3.41` sur LFM2.5 ; `8.10` vs `4.96` sur Qwen4 ; `4.73` vs `2.62` sur Gemma-4 ; `6.43` vs `4.81` sur Dense).
   - **Cause racine mesurée** : le budget `slab=4096 MB` est **trop petit et statique**. Pendant 48 tokens, SlabLLM relit **6.4 GB à 31.4 GB** sur le NVMe (`38–64 s` cumulés de `nvme_read_ms`).
   - Sur `Qwen4-35B-A3B` (`IQ2_M`), les blocs experts ne font que `336–448 KiB` : le NVMe tombe à **170 MB/s** (goulot IOPS / latence, pas bande passante).
2. **Modèle Dense (`Foundation-Sec-8B`)** : l'arène slab est `OFF`, mais `--spec-type ngram-map-k` ajoute du surcoût sur un prompt court sans répétition (**−25%** decode, **−31%** prefill).

### Bugs / écarts détectés pendant le duel
1. **Deadlock `stderr=PIPE` (script benchmark)** : `Qwen4-35B-A3B` émet ~30 warnings `unused tensor blk.40.*` ; avec `stderr=PIPE` non drainé sous Windows, le 1er essai a bloqué (`HEALTH_TIMEOUT_90S`). Corrigé en redirigeant `stderr` vers `DEVNULL`/fichier (`load=5.36s` confirmé).
2. **Label version obsolète** : `/slab/stats` retourne encore `"engine": "SlabLLM Engine v2.0"` au lieu de `"v2.2.0"`.
3. **Mode `reasoning` par défaut** : `LFM2.5`, `Gemma-4` et `Qwen4` consomment les 48 tokens dans la phase reasoning interne (`preview=""`). Utile pour benchmark pur, à noter pour les tests qualité texte.

---

## 3. Plan d'action concret pour `SlabLLM v2.3` (pour battre `llama.cpp` aussi en Decode)

1. **Budget Slab dynamique** (`GlobalMemoryStatusEx`) : au lieu de fixer `4096 MB` alors que **15–19 GB** sont libres, allouer `min(total_virtual_mb, ram_libre * 0.70 - marge_os)`. Résultat attendu : `hit_rate` de `39–48%` → **`85–99%`**, éliminant les `26–31 GB` relus sur NVMe.
2. **Désactiver `--spec-type ngram-map-k` par défaut sur Dense / prompts courts** : supprimer la perte de `25%` sur `Foundation-Sec-8B`.
3. **Regrouper / précharger par batch (`IQ2_M` Qwen4)** : réduire la latence des lectures `336 KiB` (actuellement `170 MB/s`).
4. **Mettre à jour la chaîne `/slab/stats`** : `"SlabLLM Engine v2.2"` (puis `v2.3`).
