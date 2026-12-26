# Paiton `ms1` Fork — Qwen4-35B-A3B stabilisé pour Minisforum MS-S1 MAX + Radeon AI PRO R9700

Fork minimal de [`Eliovp-BV/paiton-vllm-plugin`](https://github.com/Eliovp-BV/paiton-vllm-plugin) (image `r2.6`, `20261222-r2.6`) adapté à `ms1` (qui héberge à la fois les agents de codage sur la R9700 et `tresogo-llm` / `tresogo-gemma4-12b` Vulkan sur la 8060S) :

- **Machine** : Minisforum MS-S1 MAX (AMD Ryzen AI MAX+ 395, 16c/32t, **123 GiB RAM unifiée**, Fedora 44 Server)
- **GPU 1 (Paiton, port `8000`)** : AMD Radeon AI PRO R9700 (`gfx1201`, 32 Go GDDR6, sélectionnée par UUID ROCm, port chipset ESP4B PCIe Gen3 ×4)
- **GPU 2 (iGPU, port `8001`)** : AMD Radeon 8060S (`gfx1151`, PCI `1002:1586`, `llama.cpp` Vulkan, ~28 Go RAM unifiée)

## Configuration production retenue (`r2.6` — validée le 26/12/2026)

```ini
PodmanArgs=--ipc=host --ulimit core=0
Exec=--weights 3bit-lowrefusal --vision --extend-cache ram --host-cache-gib 12 --exact-prefill --thinking on --max-num-seqs 8
```

### Pourquoi chaque réglage

1. **Base upstream `r2.6` (`qwen4-35b-a3b-rocm10-vllm029-20261222-r2.6`)** : bénéficie des améliorations `r2.5`/`r2.6` (dont le cache de compilation étendu et `--kv-host auto` 3-bit disponible en option pour du 1M sans prefix-cache), tout en conservant `--extend-cache ram` pour le **prefix caching exact** indispensable en boucles agentiques.
2. **`--weights 3bit-lowrefusal` + `PAITON_Q4_TREE=1` + `--max-num-seqs 8`** :
   - Modèle non censuré avec **Draft Tree actif** (`tree step 1, accepted 7`, `cache_as: 3bit`, repli instantané via `Environment=PAITON_Q4_TREE=0`).
   - **Important** : `--max-num-seqs 8` est requis pour que les buffers n-gram allouent 8 lignes et activent réellement le Draft Tree (en dessous de 8, `q4tree` retombe en chaîne linéaire). Plafonner la concurrence à 4–6 côté client/LiteLLM pour éviter le thrashing PCIe sous rafales d'agents.
3. **`--extend-cache ram --host-cache-gib 12` avec `--vision`** :
   - **Sous le seuil des 1 024 pages** (`416` blocs carte + `562` blocs hôte = **`978` pages < 1 024**) → conserve la voie rapide des noyaux prefill (`keys arena 703 MiB`, **~852K tokens sur R9700**, **1,80M tokens KV au total**).
   - **Libère 36 GiB de RAM hôte** par rapport à 48 GiB (`MemAvailable ≈ 41–54 GiB`).
4. **Retrait de `COPY16` avec `--prefix-cache`** : 7 drafts (QSA ring 16 lignes), évite le blocage `HSA_STATUS_ERROR_ILLEGAL_INSTRUCTION`.
5. **Toutes les gardes upstream préservées** : `--exact-prefill` obligatoire avec `--extend-cache` (garde G5 + pas de fuite `+0,65 GiB` avec `--vision`), `retention=8192`, `gpu-memory-utilization=0.92`, `PAITON_VRAM_HEADROOM_MIB=1024`, `--thinking on`, clé API hors git (`~/.config/paiton-ms1/api.env`), `--ulimit core=0` contre les core dumps multi-Go.
6. **Sécurité & observabilité système** :
   - [r9700-compute.service](systemd/r9700-compute.service) : fixe le profil DPM `COMPUTE` (profil 5) sur la R9700 au boot.
   - [paiton-hsa-watch.service](systemd/paiton-hsa-watch.service) : watchdog `journalctl` qui redémarre automatiquement `paiton.service` en cas de `HSA_STATUS_ERROR` / `Queue error`.
   - Drop-in `paiton.container.d/expert-tap.conf` : alimente le moniteur live `paiton-ui`.

## Relevé au démarrage sur `ms1` (`r2.6`, 26/12/2026)

| Indicateur | Avant (`r2.4` `48 GiB` + `COPY16`) | `r2.6` (`12 GiB` + `7 drafts` + `8 seqs` + Draft Tree) |
| --- | ---: | ---: |
| Blocs KV sur carte R9700 | `309` (`~632K` tok) | **`416` (`~852K` tok, +35 %)** |
| `keys arena` sur R9700 | `2 809 MiB` | **`703 MiB` (-75 %)** |
| Pages totales (`card + host`, seuil rapide `1 024`) | `2 557` (**voie lente**) | **`978 < 1 024` (voie rapide)** |
| KV total (`GPU + RAM 12 GiB`) | — | **`1 801 544` tokens** |
| Draft Tree (`PAITON_Q4_TREE=1`) | inactif sous 8 seqs | **actif (`tree step 1, accepted 7`)** |
| Préemptions (`verify_correctness.py`, 8 concurrents) | `6 574` / `4 741` req | **`0`** |

## Vérification de justesse & vitesse (`r2.6`, 26/12/2026)

Exécutée sur `localhost/paiton-ms1:r2.6` (`3bit-lowrefusal`, Draft Tree actif, `--exact-prefill`, `--extend-cache ram --host-cache-gib 12`, `--vision`, `--thinking on`, `--max-num-seqs 8`) via [bench/verify_correctness.py](bench/verify_correctness.py) :
- **Code Go 1 200 tokens** : **261,7 tok/s** en greedy (Draft Tree actif, **+17,2 %** vs 223,2 tok/s en échantillonné).
- **138K Go, 5 valeurs cachées + 1ᵉʳ fichier (`thinking=False` et `thinking=True`)** : **5/5 + fichier OK** en froid (`14,27 s` / `15,90 s`), chaud sur carte (`1,097 s` / `1,384 s`, `131 072` tokens cachés, **identique au caractère près**) et reprise (`exact_match=True`).
- **Maths + Go copy-rename (`thinking=True`)** : **4/4** séquentiel (**`528–553 tok/s`** sur Go copy-rename) et **4/4** en 8-way concurrent (**`238–299 tok/s`** par flux).
- **Test anti-starvation (prompt 103K sous 7 décodeurs simultanés)** : `TTFT = 15,60 s`, `needle_ok = True`, les 7 agents en fond continuent à **`100–164 tok/s`** chacun (**~908 tok/s agrégés**), **`0` préemption**.
- **Vision multi-images (2 PNG)** : OK en `thinking=False` (`0,104 s`) et `thinking=True` (`0,360 s`).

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

- **Plafond côté LiteLLM** : `max_parallel_requests: 6` sur le déploiement Paiton afin de bénéficier du Draft Tree (`--max-num-seqs 8`) sans jamais saturer le bus PCIe Gen3 ×4.
- **Limites matérielles de `ms1`** : le PCIe Gen3 ×4 vient du port chipset ESP4B (non modifiable par logiciel) ; les `.so` Paiton étant compilés pour `gfx1201`, la 8060S (`gfx1151`) reste un moteur séparé (`tresogo-gemma4-12b` / `qwen4-igpu`).
