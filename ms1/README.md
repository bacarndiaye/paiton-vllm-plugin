# Paiton `ms1` Fork — Qwen4-35B-A3B stabilisé pour Minisforum MS-S1 MAX + Radeon AI PRO R9700

Fork minimal de [`Eliovp-BV/paiton-vllm-plugin`](https://github.com/Eliovp-BV/paiton-vllm-plugin) (image `r2.4`) adapté à `ms1` (qui héberge à la fois les agents de codage sur la R9700 et `tresogo-llm` via `qwen4-igpu` Vulkan sur la 8060S) :

- **Machine** : Minisforum MS-S1 MAX (AMD Ryzen AI MAX+ 395, 16c/32t, **123 GiB RAM unifiée**, Fedora 44 Server)
- **GPU 1 (Paiton, port `8000`)** : AMD Radeon AI PRO R9700 (`gfx1201`, 32 Go GDDR6, sélectionnée par UUID ROCm, port chipset ESP4B PCIe Gen3 ×4)
- **GPU 2 (`qwen4-igpu` / `tresogo-llm`, port `8001`)** : AMD Radeon 8060S (`gfx1151`, PCI `1002:1586`, `llama.cpp` Vulkan, ~28 Go RAM unifiée)

## Configuration production retenue (validée avec Claude Opus 5.5)

```ini
Exec=--weights 3bit-lowrefusal --vision --extend-cache ram --host-cache-gib 12 --exact-prefill --thinking on --max-num-seqs 4
```

### Pourquoi chaque réglage (leçons d'exploitation sous 15 agents simultanés)

1. **`--weights 3bit-lowrefusal` + `PAITON_Q4_TREE=1`** : modèle non censuré avec Draft Tree activé (`cache_as: 3bit`, mêmes noyaux compilés que `3bit`, vérifié bit-identique 5/5 sur 138K tokens avec et sans réflexion ; repli instantané possible via `Environment=PAITON_Q4_TREE=0`).
2. **`--extend-cache ram --host-cache-gib 12` avec `--vision`** :
   - **Sous le seuil des 1 024 pages** (`407` blocs carte + `562` blocs hôte = **`969` pages < 1 024**) → conserve la voie rapide des noyaux prefill (`keys arena` réduite de `2 809 MiB` → `703 MiB`, récupérant **+98 blocs KV** sur la R9700 : `407` blocs ≈ `833K` tokens sur carte, `1,78M` tokens au total).
   - **Libère 36 GiB de RAM hôte** par rapport à 48 GiB (`MemAvailable ≈ 46 GiB` au lieu de `9,5 GiB`, éliminant la pression swap sur `qwen4-igpu` / `tresogo-llm`).
   - Conserve ~7 sessions de 160K en veille en RAM hôte pour des reprises en ~1,7 s au lieu de 14 s à froid.
3. **Retrait complet de `COPY16` avec `--prefix-cache`** : 0 % utilisé en multi-agents, doublait le QSA ring (`32 → 16` lignes), et principal suspect du blocage `HSA_STATUS_ERROR_ILLEGAL_INSTRUCTION` observé en mono-requête 16 lignes.
4. **`--max-num-seqs 4`** : 4 sessions actives × ~158K ≈ 632K tiennent entièrement dans les `407` blocs sur la R9700 → supprime la cascade de préemptions et le livelock PCIe Gen3 ×4 ; les requêtes supplémentaires attendent proprement en file sans consommer de KV.
5. **Toutes les gardes upstream préservées** : `--exact-prefill` obligatoire avec `--extend-cache` (garde G5 + pas de fuite `+0,65 GiB` avec `--vision`), `retention=8192`, `gpu-memory-utilization=0.92`, `PAITON_VRAM_HEADROOM_MIB=1024`, `--thinking on`, clé API hors git (`~/.config/paiton-ms1/api.env`).
6. **Sécurité & réactivité système** :
   - [r9700-compute.service](systemd/r9700-compute.service) : fixe le profil DPM `COMPUTE` (profil 5) sur la R9700 au boot.
   - [paiton-hsa-watch.service](systemd/paiton-hsa-watch.service) : watchdog `journalctl` qui redémarre automatiquement `paiton.service` en cas de `HSA_STATUS_ERROR` / `Queue error` (blocage silencieux où `/health` reste 200).

## Relevé au démarrage sur `ms1` (18/12/2026)

| Indicateur | Avant (`48 GiB` + `COPY16` + `8 seqs`) | Après (`12 GiB` + `7 drafts` + `4 seqs`) |
| --- | ---: | ---: |
| Blocs KV sur carte R9700 | `309` (`~632K` tok) | **`407` (`~833K` tok, +32 %)** |
| `keys arena` sur R9700 | `2 809 MiB` | **`703 MiB` (-75 %)** |
| Pages totales (`card + host`, seuil rapide `1 024`) | `2 557` (**voie lente**) | **`969 < 1 024` (voie rapide)** |
| QSA ring | `32 rows (15 drafts)` | **`16 rows (7 drafts)`** |
| VRAM libre R9700 au démarrage | `1,59 GiB` (`1,12 GiB` sous charge) | **`3,33 GiB`** |
| RAM hôte disponible (`MemAvailable`) | `9,5 GiB` (`qwen4-igpu` swappé) | **`46 GiB`** |
| Préemptions | `6 574` / `4 741` req (`1,39/req`) | **`0`** |

## Vérification de justesse (`verify_correctness.py`)

Exécutée sur `3bit-lowrefusal` + `PAITON_Q4_TREE=1` + `--exact-prefill` + `--extend-cache ram` + `--vision` + `--thinking on` ([bench/verify_correctness.py](bench/verify_correctness.py)) :
- **138K Go, 5 valeurs cachées + 1ᵉʳ fichier (`thinking=False` et `thinking=True`)** : **5/5 + fichier OK**, reprise RAM hôte **identique au caractère près** au froid (`1,66 s` / `1,87 s`, `98,0 %` cache hit, `66 in the host pool` confirmé).
- **Maths + Python de tête (`thinking=True`)** : **4/4** seul et en parallèle.
- **Vision multi-images (2 PNG)** : OK en `thinking=False` (`0,163 s`) et `thinking=True` (`0,346 s`).

## Déploiement sur `ms1`

1. Créer le secret hors git sur `ms1` :
   ```bash
   mkdir -p ~/.config/paiton-ms1 && chmod 700 ~/.config/paiton-ms1
   printf 'PAITON_API_KEY=<votre-cle>\n' > ~/.config/paiton-ms1/api.env
   chmod 600 ~/.config/paiton-ms1/api.env
   ```
2. Cloner / mettre à jour et déployer :
   ```bash
   git clone https://github.com/bacarndiaye/paiton-vllm-plugin.git /data/projets/paiton-ms1
   /data/projets/paiton-ms1/ms1/scripts/build-and-deploy.sh
   ```
3. Rejouer la vérification de justesse :
   ```bash
   set -a && source ~/.config/paiton-ms1/api.env && set +a
   python3 /data/projets/paiton-ms1/ms1/bench/verify_correctness.py --api-key "$PAITON_API_KEY"
   ```

## Recommandations complémentaires (hors périmètre du conteneur Paiton)

- **Protection anti-swap de `qwen4-igpu` (`tresogo-llm`)** : ajouter `--mlock` + `Ulimit=memlock=-1:-1` dans son quadlet lors d'une fenêtre de maintenance.
- **Plafond côté LiteLLM** : `max_parallel_requests: 6` sur le déploiement Paiton (4 en cours + 2 prêts en file) afin que le surplus bascule sur Strata/GLM.
- **Limites matérielles de `ms1`** : le PCIe Gen3 ×4 vient du port chipset ESP4B (non modifiable par logiciel) ; les `.so` Paiton étant compilés pour `gfx1201`, la 8060S (`gfx1151`) reste un moteur séparé (`qwen4-igpu`).
