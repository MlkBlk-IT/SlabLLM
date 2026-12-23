# Présentation technique — SlabLLM / SlabStudio

Malik Belkacemi · MlkBlk-IT · Montréal, Canada

À l’attention des équipes de recherche et d’ingénierie,

Je suis étudiant en informatique et je sollicite une revue technique de SlabLLM, un projet d’inférence locale intégré à SlabStudio. Je cherche à étudier l’exécution de modèles MoE de 40B à 95B au format GGUF non modifié sur des portables courants, avec une RAM limitée et sans GPU dédié. La conception vise un plafond de 75 % de RAM système et cherche à éviter une pagination pénalisante. Les essais consignés ne démontrent pas un plafond universel ni une absence totale de pagination.

Je me suis reconverti de la restauration, où j’ai travaillé comme chef et gérant, vers l’informatique. Je prépare le DEP en soutien informatique (5229) à l’EMICA à Montréal, avec un stage prévu d’août à octobre 2027. J’ai conduit le projet seul avec un budget déclaré de zéro dollar, en dirigeant des agents de programmation et en contrôlant leurs travaux par des tests. Ces éléments de parcours relèvent de ma déclaration personnelle.

Sur un Dell Latitude 5420, i7-1185G7, 32 Go de RAM, en mode CPU seul, la batterie locale v3.9 rapporte 8,879 jetons/s en décodage pour Flint sur un prompt court. Les essais longs vont de 3,532 à 7,250 jetons/s. NemoChonk 95B atteint 3,203 jetons/s sur un essai complémentaire de 128 jetons, avec un pic de RAM système de 72,16 % et sans référence stock. Sur Qwen4, le décodage v3.9 reste inférieur au stock de 5,4 % et 0,7 % sur les prompts court et long.

J’invite les équipes de Google DeepMind, Microsoft Research, Amazon Science et des laboratoires universitaires, ainsi que les contributeurs de llama.cpp, à examiner le protocole et les résultats.

Sur le Dell Latitude 5420 (32 Go, CPU seul), SlabStudio a généré sur 3/3 modèles, contre 1/3 pour LM Studio, Jan et Unsloth Desktop. Sur Flint, le pic SlabStudio atteint 71,64 % de RAM système. Sur LFM2.5 au prompt moyen, les débits sont de 25,215 (SlabStudio), 22,582 (Jan), 21,643 (Unsloth) et 20,075 jetons/s (LM Studio, estimation client). Jan et Unsloth ont chargé la DLL CPU icelake comme SlabStudio en AVX-512 ; LM Studio utilisait AVX2. Une seule passe par cellule limite la portée du classement.

SlabStudio-Portable est annoncé à 192,8 MiB hors données et journaux dans le journal de progression. Le comptage local du bundle donne 202 408 411 octets au total, données et journaux inclus. Les six rapports PDF bilingues couvrent la recherche technique et les deux comparatifs. Leurs noms et empreintes figurent dans INDEX.md.

Je souhaite recevoir une évaluation technique, des critiques constructives et des reproductions indépendantes sur d’autres machines. Je suis également ouvert au mentorat, à une collaboration ou à une occasion de stage ou de recherche auprès de laboratoires universitaires, d’équipes industrielles ou de la communauté llama.cpp.

Je vous remercie de votre attention.

Malik Belkacemi  
MlkBlk-IT · Montréal, Canada

Les preuves et limites figurent dans [Méthodologie](METHODOLOGY.md) et [Limites et reproductibilité](LIMITATIONS_AND_REPRODUCIBILITY.md). Sources locales principales dans le dossier v39 des benchmarks, bench_v39_6models.json, bench_v39_complement.json et lmstudio_vs_slabstudio.json.
