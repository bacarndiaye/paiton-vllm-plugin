# Paiton `ms1` Fork — Qwen4-35B-A3B optimisé pour Minisforum MS-S1 MAX + Radeon AI PRO R9700

Fork ciblé de [`Eliovp-BV/paiton-vllm-plugin`](https://github.com/Eliovp-BV/paiton-vllm-plugin) (image `r2.4`) adapté à la configuration matérielle de `ms1` :

- **Machine** : Minisforum MS-S1 MAX (AMD Ryzen AI MAX+ 395, 16c/32t, **128 Go RAM unifiée**, Fedora 44 Server)
- **GPU principal (inférence)** : AMD Radeon AI PRO R9700 (`gfx1201`, 32 Go GDDR6, dédiée headless)
- **iGPU présent sur la machine** : AMD Radeon 8060S (`gfx1151`, PCI `1002:1586`)

## Ce que ce fork débloque pour `ms1`

Par rapport à la configuration `r2.4` standard (`--weights 3bit-lowrefusal --vision --prefix-cache --exact-prefill`), ce fork (`ms1/release/container_entrypoint.py` + `ms1/release/engine-profile.json` + image `localhost/paiton-ms1:r2.4`) apporte :

1. **Passage sur `--weights 3bit` standard + Draft Tree (`PAITON_Q4_TREE=1`, `PAITON_Q4_TREE_MAX_CTX=0`)** : la variante `3bit-lowrefusal` désactivait le draft tree ; `3bit` standard l'active avec M-RoPE et la vision.
2. **Déblocage de `--extend-cache ram --host-cache-gib 48` AVEC `--vision`** : `kv_pager.py` réserve déjà `VISION_RESERVE = 2 GiB`, le blocage n'était qu'une garde de release dans `container_entrypoint.py`. Résultat : le pool KV passe de **827 936 tokens (1,66×)** à **4 807 192 tokens (9,62×)** en exploitant 48 Go de RAM hôte pour hiberner les sessions inactives au lieu de préempter/recalculer.
3. **Déblocage de `PAITON_Q4_COPY16=1` AVEC `--prefix-cache` (`PAITON_MS1_ALLOW_COPY16_PC=1`)** : conserve la fenêtre de copie 16 lignes (15 tokens copiés vérifiés par step) tout en gardant `--block-size 2048` et `--max-num-batched-tokens 2176`, décisif en édition/refactoring de code.
4. **`--fast-prefill` autorisé avec `--extend-cache`** (tout en gardant `PAITON_FN_QSA_ROWS_FAST` désactivé pour la sûreté du prefix cache) + `--prefix-cache-retention-interval 4096` (au lieu de 8192).
5. **Récupération de VRAM sur R9700 headless** : `--gpu-memory-utilization 0.96`, `PAITON_VRAM_HEADROOM_MIB=384` (au lieu de 1024) et `per_process_memory_fraction:0.98` (+1,2 GiB de KV sur carte même avec `--vision` et 12 requêtes).
6. **Concurrence portée jusqu'à 12–16 requêtes (`SEATS_PC = 16`, déployé à `--max-num-seqs 12`)** au lieu du plafond à 8.
7. **Support natif du dual-GPU `ms1`** : `check_gpu()` laisse passer l'iGPU Strix Halo (`0x1002:0x1586`) sans bind-mount fragile, et `PAITON_API_KEY` est lu depuis un `EnvironmentFile` hors git (`~/.config/paiton-ms1/api.env`).
8. **Profil DPM `COMPUTE` persistant sur la R9700** (`ms1/scripts/set-r9700-compute.sh` + `r9700-compute.service`).

## Benchmarks mesurés sur `ms1` (avant / après)

Script reproductible : [`ms1/bench/bench_code.py`](bench/bench_code.py).

| Scénario | Baseline (`r2.4`, `3bit-lowrefusal`, `exact-prefill`, sans `extend-cache`, sans `tree`, sans `copy16`) | Fork `paiton-ms1:r2.4` (`3bit`, `tree`, `copy16`, `extend-cache 48G`, `fast-prefill`, `12 seqs`, `vision`) | Gain |
| --- | ---: | ---: | ---: |
| Capacité KV cache totale | 827 936 tokens (1,66× @ 500K) | **4 807 192 tokens (9,62× @ 500K)** | **×5,8** |
| Préemptions en prod / stress 900K (6 × 149K) | 1 383 préemptions / 1 364 req en prod | **0 préemption** | **-100 %** |
| Reprise session 149K après 5 autres sessions (892K cumulés) | Éjection + recalcul (~15,4 s) | **1,69 s (96,4 % cache hit depuis RAM hôte)** | **×9,1** |
| Édition / copie de code Go (1 req, T=0) | 409,9 tok/s decode (303,6 E2E) | **524,3 tok/s decode (378,1 E2E ; 521,3 E2E au tour 2)** | **+28 %** |
| Prefill froid 20K tokens (TTFT) | 1,825 s | **1,614 s** | **+13 %** |
| Decode 20K (1 req) | 415,4 tok/s | **429,1 tok/s** | +3,3 % |
| Concurrence 12 agents (code Go court) | plafonné à 8 reqs (4 en attente) | **1 157,5 tok/s agrégés** (12 reqs simultanées) | **×1,93 vs 8-way 20K** |
| Vision multi-images (2 PNG après stress 900K) | 1 image testée OK | **2 images OK (`0,063 s` TTFT, `413,7 tok/s`)** | Validé |

## Déploiement sur `ms1`

1. Créer le fichier secret (hors git) sur `ms1` :
   ```bash
   mkdir -p ~/.config/paiton-ms1 && chmod 700 ~/.config/paiton-ms1
   printf 'PAITON_API_KEY=<votre-cle>\n' > ~/.config/paiton-ms1/api.env
   chmod 600 ~/.config/paiton-ms1/api.env
   ```
2. Cloner et déployer :
   ```bash
   git clone https://github.com/bacarndiaye/paiton-vllm-plugin.git /data/projets/paiton-ms1
   /data/projets/paiton-ms1/ms1/scripts/build-and-deploy.sh
   ```
3. Lancer le benchmark :
   ```bash
   set -a && source ~/.config/paiton-ms1/api.env && set +a
   python3 /data/projets/paiton-ms1/ms1/bench/bench_code.py --api-key "$PAITON_API_KEY" --stress-long
   ```

## Note matérielle (pistes suivantes)

- Le lien PCIe amont de la R9700 sur `ms1` (`00:03.1 → 65:00.0 → 66:04.0 → 68:00.0`) est actuellement négocié en **PCIe 3.0 ×4** (`8.0 GT/s ×4 ≈ 3,1 Go/s`). Passer sur un lien PCIe 4.0 ×4 (~6,3 Go/s) diviserait encore par ~2 les temps de reprise `--extend-cache` (de ~1,7 s vers ~0,9 s sur 149K) et la latence de la table PLE UVA (19,7 Go en RAM hôte).
- L'iGPU **Radeon 8060S (`gfx1151`)** est toujours libre à 0 % sur `ms1` : en cas de saturation au-delà de 12 agents simultanés, un 2ᵉ worker (`vLLM ROCm gfx1151` ou `llama.cpp`) derrière un routeur sticky-prefix peut absorber le surplus.
