# SlabLLM

![Bannière SlabLLM](assets/brand-hero.svg)

[![GitHub stars](https://img.shields.io/github/stars/MlkBlk-IT/SlabLLM?style=flat-square&label=stars)](https://img.shields.io/github/stars/MlkBlk-IT/SlabLLM)
[![Version](https://img.shields.io/github/v/tag/MlkBlk-IT/SlabLLM?style=flat-square&label=version)](https://img.shields.io/github/v/tag/MlkBlk-IT/SlabLLM)
[![License](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](https://img.shields.io/badge/license-MIT-blue)
[![Workflow status](https://img.shields.io/github/actions/workflow/status/MlkBlk-IT/SlabLLM/ci.yml?branch=main&style=flat-square)](https://img.shields.io/github/actions/workflow/status/MlkBlk-IT/SlabLLM/ci.yml)
[![Platform](https://img.shields.io/badge/platform-Rust%20%C2%B7%20Windows%20%C2%B7%20macOS%20%C2%B7%20Linux-teal?style=flat-square)](https://img.shields.io/badge/platform-Rust%20%C2%B7%20Windows%20%C2%B7%20macOS%20%C2%B7%20Linux-teal)

[English](README.md)

> Moteur d’inférence CPU à mémoire bornée, avec lecture directe des modèles sous Windows, macOS et Linux.

## Architecture

![Vue d’architecture](assets/architecture.svg)

## Mesures vérifiées

| Mesure | Relevé vérifié |
|---|---|
| Lectures directes NVMe groupées | 1 258 à 2 630 Mo/s (+109 %); IoRing en option |
| Dernier tag public | v2.0.0; la compilation locale annoncée en v4.1 ne correspond pas à un tag public |
| Mesure MoE propre après téléchargement | En attente |
| SlabStudio Portable | v6.4.0; 1 075 sommes SHA-256 relevées |
| Qwen3.8-Flash-Next 177B | Cinq essais consignés; chargement à froid 8,26 s; 2,28–2,90 pp t/s; génération 1,31–1,42 t/s |
| Observations mémoire Qwen | 46,10–57,23 % de succès cache; pic RAM échantillonné 74,97 %; 0,00 ms de repacking; compteur raw à 0 |
| Mesure d’écriture NVMe | Variation physique non mesurée |

Les relevés datés du 2026-12-24 sont indiqués. La variation physique des écritures NVMe du test Qwen n’a pas été mesurée.

## Démarrage rapide

```sh
git clone https://github.com/MlkBlk-IT/SlabLLM.git
cd SlabLLM
```

Consultez les instructions d’installation et d’exécution adaptées à la plateforme dans les fichiers du projet. Cet aperçu ne suppose aucune commande d’installation.

## Écosystème

[MlkBlk-IT](https://github.com/MlkBlk-IT/MlkBlk-IT) · [AVX512-Studio](https://github.com/MlkBlk-IT/AVX512-Studio) · [Smart-MCP-Router](https://github.com/MlkBlk-IT/Smart-MCP-Router) · [Unified-Memory-MCP](https://github.com/MlkBlk-IT/Unified-Memory-MCP) · [unified-agent-env](https://github.com/MlkBlk-IT/unified-agent-env)

## Licence

MIT. Voir [LICENSE](LICENSE).
