# Paiton `ms1` Fork — Qwen4-35B-A3B durci pour Minisforum MS-S1 MAX + Radeon AI PRO R9700

Fork minimal de [`Eliovp-BV/paiton-vllm-plugin`](https://github.com/Eliovp-BV/paiton-vllm-plugin) (image `r2.4`) adapté à `ms1` (qui sert à la fois les sessions `claude-local` et la prod `tresogo-llm`) :

- **Machine** : Minisforum MS-S1 MAX (AMD Ryzen AI MAX+ 395, 16c/32t, **128 Go RAM unifiée**, Fedora 44 Server)
- **GPU principal (inférence)** : AMD Radeon AI PRO R9700 (`gfx1201`, 32 Go GDDR6, sélectionnée par UUID ROCm)
- **iGPU présent sur la machine** : AMD Radeon 8060S (`gfx1151`, PCI `1002:1586`)

## Principes de conception (justesse & stabilité prod d'abord)

Toutes les gardes critiques d'upstream sont **conservées** :
- **`--exact-prefill` obligatoire avec `--extend-cache`** : garde upstream G5 respectée (évite les divergences constatées avec `--fast-prefill` lors des mouvements vers la RAM hôte, ainsi que la rétention +0,65 GiB avec `--vision`).
- **Marges VRAM & concurrence upstream intactes** : `--gpu-memory-utilization 0.92`, `PAITON_VRAM_HEADROOM_MIB=1024`, `per_process_memory_fraction:0.95`, `--max-num-seqs 8`, `--prefix-cache-retention-interval 8192`.
- **`--thinking on` conservé** : la réflexion reste active par défaut.
- **`--vision` conservé** et **clé API hors git** (`EnvironmentFile=%h/.config/paiton-ms1/api.env`).

## Ce que le fork débloque spécifiquement pour `ms1`

1. **Poids `--weights 3bit-lowrefusal` (non censuré) + Draft Tree activé (`PAITON_Q4_TREE=1`, `PAITON_Q4_TREE_MAX_CTX=0`)** : upstream laissait `3bit-lowrefusal` en *chain draft* faute de gate QA sur ce jeu de poids ; le fork l'active et le valide ci-dessous (reprise RAM hôte bit-identique, réflexion ON/OFF, vision, concurrence).
2. **`--extend-cache ram --host-cache-gib 48` autorisé avec `--vision`** : `kv_pager.py` réserve déjà `VISION_RESERVE = 2 GiB`, seul l'entrypoint bloquait la combinaison. Le pool KV passe de **827 936 tokens (1,66×)** à **4 733 434 tokens (9,47×)** avec `retention=8192` (~12–13 sessions de 140K en RAM hôte), éliminant les préemptions.
3. **`PAITON_Q4_COPY16=1` opt-in avec `--prefix-cache` (`PAITON_MS1_ALLOW_COPY16_PC=1`)** : fenêtre de copie 16 lignes (15 tokens copiés vérifiés par step) tout en conservant `block_size=2048` et `max_num_batched_tokens=2176`, validée en justesse sur 4 renommages Go réels et en reprise RAM hôte.
4. **Tolérance native de l'iGPU Strix Halo (`0x1002:0x1586`)** dans `check_gpu()` (plus besoin de bind-mount manuel sur l'entrypoint).
5. **Profil DPM `COMPUTE` persistant sur la R9700** ([set-r9700-compute.sh](scripts/set-r9700-compute.sh) + [r9700-compute.service](systemd/r9700-compute.service)).

## Vérification de justesse, reprise RAM hôte et performances (`verify_correctness.py`)

Exécuté en direct sur `ms1` avec la configuration déployée (`3bit-lowrefusal`, `TREE`, `COPY16`, `--exact-prefill`, `--extend-cache ram --host-cache-gib 48`, `--vision`, `--thinking on`, `retention=8192`, `max-num-seqs=8`, `gpu-mem=0.92`, `headroom=1024 MiB`) :

| Test ([bench/verify_correctness.py](bench/verify_correctness.py)) | Résultat | Détails mesurés |
| --- | --- | --- |
| **T1a — 138K tokens Go, 5 valeurs + 1ᵉʳ fichier (`thinking=False`)** | **5/5 + fichier OK, identique au caractère près** | Froid `14,13 s` → Cache carte `1,09 s` (`131K` hit) → **Reprise RAM hôte `1,66 s` (`135K` = 98,0 % hit, ×8,5 vs froid)** — log confirmé : `66 in the host pool` |
| **T1b — 138K tokens Go, 5 valeurs + 1ᵉʳ fichier (`thinking=True`)** | **5/5 + fichier OK, identique au caractère près** | Froid `15,85 s` (`157` tok) → Cache carte `1,38 s` → **Reprise RAM hôte `1,87 s` (`135K` = 98,0 % hit, ×8,5 vs froid, `157` tok identiques)** — log confirmé : `66 in the host pool` |
| **T2a — Maths + exécution Python de tête (`thinking=True`)** | **4/4 seul, 4/4 en parallèle (8-way)** | `7843*67=525481`, `9157*89=814973`, `sum(i*i,1..16)%97=41`, `sum(i*i,1..22)%97=12` (`0,13–0,27 s`) |
| **T2b — 4 renommages de vraies fonctions Go (`COPY16`)** | **4/4 seul, 4/4 en parallèle (8-way)** | Décodage mono-req : **`712,0` à `861,3 tok/s`** ; en 8-way : **`243–305 tok/s`** par requête |
| **T3 — Affamement : prompt 103K pendant 7 décodeurs actifs** | **Aiguille exacte (`needle_ok=True`), pas d'affamement** | TTFT 103K = **`15,36 s`** (~1,3× le temps seul), pendant que les 7 décodeurs tournent à `111–169 tok/s` chacun |
| **T4 — Vision multi-images (2 PNG après stress 1,5M tokens)** | **OK en `thinking=False` et `thinking=True`** | `0,163 s` (sans réflexion) / `0,346 s` (avec réflexion) |
| **Stabilité & VRAM** | **0 préemption, marge VRAM sûre** | VRAM au repos : **`30,27 / 31,86 GiB` (`1,59 GiB` libres / `3,36 GiB` physical_free)** |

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
3. Rejouer la vérification de justesse (inclut la reprise RAM hôte et la réflexion) :
   ```bash
   set -a && source ~/.config/paiton-ms1/api.env && set +a
   python3 /data/projets/paiton-ms1/ms1/bench/verify_correctness.py --api-key "$PAITON_API_KEY"
   ```

## Limites matérielles de `ms1` (pour référence)

- **PCIe Gen3 ×4 (`8.0 GT/s ×4`)** : vient du port chipset de l'ESP4B — non corrigeable par configuration logicielle, uniquement matériellement en déplaçant la R9700 sur le slot interne Gen4.
- **Radeon 8060S (`gfx1151`)** : les binaires natifs de Paiton (`/opt/paiton/q4/*.so`) étant compilés uniquement pour `gfx1201`, la 8060S ne peut pas partager le moteur ni le KV cache de Paiton ; l'exploiter demanderait un second moteur indépendant avec son propre cache.
