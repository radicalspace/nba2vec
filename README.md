# nba2vec

**Learning player embeddings from raw NBA tracking data.**

nba2vec trains a spatio-temporal Transformer to recognize an NBA player purely from how he moves. Every game from the 2015-16 season is represented as ten player points and a ball point moving on a court. The model reads a ~7.7-second window of that motion, focuses on one player, and produces a single vector. Windows from the same player are pulled together, windows from different players are pushed apart, and the result is an **embedding space in which players with similar movement behavior end up near each other**.

Play-by-play data can optionally be added as extra context (who has the ball, what actions happen), so the space reflects not only *where* a player moves but also *what he does*.

> **Status:** research / hobby project. The full pipeline (preprocessing, training, evaluation, export, visualization, animation) runs end to end and has been tested on subsets of the data. Full-scale results have not been reported yet; see [Results](#results).

---

## Table of contents

1. [What you get](#what-you-get)
2. [How it works (overview)](#how-it-works-overview)
3. [Repository layout](#repository-layout)
4. [Data](#data)
5. [Installation](#installation)
6. [Quick start](#quick-start)
7. [Step 1: Preprocessing](#step-1-preprocessing)
8. [Step 2: The model](#step-2-the-model)
9. [Step 3: Training](#step-3-training)
10. [Position-specific embedding spaces](#position-specific-embedding-spaces)
11. [Step 4: Visualization and clustering](#step-4-visualization-and-clustering)
12. [Step 5: Watching the space grow (animation)](#step-5-watching-the-space-grow-animation)
13. [Using the embeddings](#using-the-embeddings)
14. [Command-line reference](#command-line-reference)
15. [Output files reference](#output-files-reference)
16. [Evaluation and suggested experiments](#evaluation-and-suggested-experiments)
17. [Results](#results)
18. [Design decisions](#design-decisions)
19. [Limitations and caveats](#limitations-and-caveats)
20. [Troubleshooting](#troubleshooting)
21. [Roadmap](#roadmap)
22. [References](#references)
23. [Data attribution, disclaimer, and license](#data-attribution-disclaimer-and-license)

---

## What you get

- A **preprocessing pipeline** that turns SportVU tracking logs into fixed-size, model-ready windows: resampled, smoothed, court-normalized, with 16 movement features per entity per frame.
- Optional **play-by-play integration** that attaches possession, score margin, event counts, and per-player action labels (shots, assists, rebounds, and so on) to every window.
- A **factorized spatio-temporal Transformer** (about 1.2M parameters at the default size) trained with a **supervised contrastive loss** and, optionally, an auxiliary action-prediction loss.
- **Held-out evaluation**: nearest-centroid player retrieval on later games the model never trained on.
- **Position filtering**: train a guards-only, forwards-only, or centers-only space.
- **Visualization tools**: a 2-D t-SNE map with k-means cluster coloring, and an **animated GIF** of the embedding space forming during training.
- A **player vector file** (`player_embeddings.npz`) you can query for similar players.

---

## How it works (overview)

```
raw SportVU logs (.7z)           play-by-play CSV (optional)
        |                                   |
        v                                   v
  +--------------------------------------------------+
  |  preprocess_sportvu.py                           |
  |  de-duplicate -> resample 25 Hz -> smooth ->     |
  |  window (7.7 s) -> orient court -> 16 features   |
  |  + PBP context + player roster                   |
  +--------------------------------------------------+
        |  processed/*.npz, player_roster.json
        v
  +--------------------------------------------------+
  |  train.py  (model.py)                            |
  |  target-centred view of each window ->           |
  |  Transformer -> unit vector -> contrastive loss  |
  |  (+ auxiliary action loss)                       |
  +--------------------------------------------------+
        |  best.pt, metrics.json, player_embeddings.npz,
        |  snapshots/, embedding_growth.gif
        v
  visualize_embeddings.py   (t-SNE + k-means map)
  animate_embeddings.py     (re-render the growth animation)
```

**The training signal is player identification.** The model is never told "this player is a stretch big." It is only asked to tell players apart from their motion. The hope, which you can test with the tools here, is that the geometry that emerges (who ends up near whom) reflects genuine similarities in role and style, beyond just "which team" or "which position."

---

## Repository layout

```
nba2vec/
|-- preprocess_sportvu.py     # logs -> windows, play-by-play context, player roster
|-- model.py                  # the Transformer encoder and the contrastive loss
|-- train.py                  # data loading, sampling, training, evaluation, export
|-- visualize_embeddings.py   # 2-D t-SNE map with k-means clusters
|-- animate_embeddings.py     # growth animation from training snapshots
`-- README.md
```

Generated at run time (not in the repo): `processed*/` (windows), `runs/*/` (checkpoints, embeddings, plots, animations).

---

## Data

This repository **does not include any data**. You need two inputs.

### 1. SportVU tracking logs (required)

Player and ball positions at 25 frames per second for the 2015-16 NBA season, one `.7z` archive per game containing one JSON file. The logs were publicly served by the NBA at one time and were later removed; a subset of games survives in a community GitHub repository, [`linouk23/NBA-Player-Movements`](https://github.com/linouk23/NBA-Player-Movements), in the folder `data/2016.NBA.Raw.SportVU.Game.Logs`.

- **Coverage is partial.** That folder holds roughly 630 games, running from the start of the season to about late January 2016, not the full 1,230-game season. The reason for the exact cutoff is not documented, and no public source for the missing games is known.
- **Game file naming:** `MM.DD.YYYY.AWAY.at.HOME.7z`, for example `01.01.2016.CHA.at.TOR.7z`.
- **Format of each JSON:** `gameid`, `gamedate`, and a list of `events`, each with home/visitor rosters and a list of `moments`. A moment is `[quarter, unix_ms, game_clock, shot_clock, null, [[team_id, player_id, x, y, radius], ...]]`, with the ball first (`team_id = -1`; for the ball, `radius` is its height in feet) followed by ten players. Coordinates are in feet on a 94 x 50 ft court.
- **Events overlap.** Consecutive events share moments, and each event spans roughly 25 seconds around its play, so the same moment appears in several events. The preprocessing de-duplicates them.

```bash
git clone https://github.com/linouk23/NBA-Player-Movements.git
# game logs are in NBA-Player-Movements/data/2016.NBA.Raw.SportVU.Game.Logs
```

Occasionally a downloaded `.7z` is corrupt (`Bad7zFile: not a 7z file`). The preprocessing skips it and continues; re-download that file if you need the game.

### 2. 2015-16 play-by-play CSV (optional, enables `--pbp`)

Event-level play-by-play for all 1,230 games, in the layout of the NBA stats play-by-play endpoint (event type, period, game clock, player ids, team ids, score margin, descriptions):

```bash
curl -L -o 2015-16_pbp.csv \
  "https://github.com/sumitrodatta/nba-alt-awards/raw/main/Historical/PBP%20Data/2015-16_pbp.csv"
```

The file is about 95 MB. It covers every game, but only the games that also have tracking data are used.

> The Hugging Face dataset `dcayton/nba_tracking_data_15_16` is built from these same two sources (its loading script downloads the same GitHub game logs and joins this same CSV). It does not contain additional games, so this project reads the sources directly, which also preserves the per-moment timestamps that the resampling needs.

---

## Installation

Developed on Python 3.12 to 3.14. A GPU is strongly recommended for full-size training, but everything runs on CPU for small configurations.

```bash
python -m venv .venv && source .venv/bin/activate

pip install numpy scipy pandas py7zr            # preprocessing (pandas only needed for --pbp)
pip install torch                               # training (install the build that matches your hardware)
pip install scikit-learn matplotlib             # visualization and animation (Pillow comes with matplotlib)
```

- `train.py` uses CUDA when available and otherwise the CPU. **Apple-silicon GPU (MPS) is not implemented.**
- The first training run converts each game's windows into memory-mappable `.npy` files (`<data_dir>/mmap/`), which roughly doubles the disk footprint of the processed data.

---

## Quick start

```bash
# 1. Windows + play-by-play context + roster
python preprocess_sportvu.py \
    --raw_dir NBA-Player-Movements/data/2016.NBA.Raw.SportVU.Game.Logs \
    --out_dir processed_pbp \
    --pbp 2015-16_pbp.csv

# 2. Train (also saves snapshots and renders the growth animation at the end)
python train.py \
    --data_dir processed_pbp \
    --roster processed_pbp/player_roster.json \
    --out_dir runs/all \
    --steps 20000

# 3. Visualize the final embedding space
python visualize_embeddings.py \
    --emb runs/all/player_embeddings.npz \
    --roster processed_pbp/player_roster.json
```

Add `--workers 0` if data-loading workers misbehave on your OS (see [Troubleshooting](#troubleshooting)).

A forwards-only space:

```bash
python train.py --data_dir processed_pbp --roster processed_pbp/player_roster.json \
    --out_dir runs/forwards --positions F --steps 20000
```

---

## Step 1: Preprocessing

`preprocess_sportvu.py` does everything between the raw logs and the training script. For every game it:

1. **Loads and de-duplicates** the moments (events overlap heavily).
2. **Splits the game into continuous segments**, one per quarter, starting a new segment at any timestamp gap larger than 500 ms.
3. **Resamples** each segment onto a uniform 25 Hz grid, because the raw timestamps are jittery.
4. **Smooths and differentiates** positions with a Savitzky-Golay filter (15-frame window, cubic) to get velocity and acceleration. This is much cleaner than finite differences on raw coordinates.
5. **Cuts fixed-length windows.** A window is 64 frames after downsampling by 3 (25 Hz to about 8.33 Hz), so it spans **7.68 seconds**. The default stride is 96 raw frames, giving 50% overlap.
6. **Filters windows**, keeping only live play with a stable lineup:
   - exactly the same 10 players (5 per team) on the court for the whole window (substitutions drop the window),
   - the game clock advancing at about real time (at least 95% of it), which removes dead balls, free throws, and timeouts.
7. **Orients the court.** If the ball spends most of the window in the left half, the whole window is rotated 180 degrees (positions, velocities, and accelerations), so every window attacks the **right-hand basket**. This uses a simple heuristic, the ball's mean x position, and can be wrong in transition.
8. **Builds 16 features** per entity per frame (below) and stores them as `float16`.

### Features

Each of the 11 entities (ball plus 10 players) gets these values at every frame. They are scaled to roughly [-1, 1] and clipped to +/-5.

| # | Feature | Notes |
|---|---|---|
| 0, 1 | `x`, `y` | court position, centered and scaled |
| 2, 3 | `vx`, `vy` | smoothed velocity (ft/s divided by 10) |
| 4 | `speed` | speed (ft/s divided by 10) |
| 5, 6 | `ax`, `ay` | smoothed acceleration (divided by 10) |
| 7, 8 | `sin_heading`, `cos_heading` | direction of motion, faded to zero when nearly stationary |
| 9, 10, 11 | `dx_hoop`, `dy_hoop`, `dist_hoop` | offset and distance to the basket being attacked |
| 12, 13, 14 | `dx_ball`, `dy_ball`, `dist_ball` | offset and distance to the ball (zeros for the ball itself) |
| 15 | `ball_height` | the ball's height (zeros for players) |

### Windows are stored once, not once per target

None of the features depend on which player is the "target," so each window is stored a single time as an `(11, T, 16)` tensor. The target player is chosen at training time, which avoids storing about 10 times as much data. The ten players are ordered by team: slots 1-5 are one team, slots 6-10 the other; slot 0 is the ball.

### Output of preprocessing

One `.npz` per game, named by NBA game id (for example `0021500492.npz`):

| Array | Shape | Meaning |
|---|---|---|
| `feats` | `(W, 11, 64, 16)` float16 | slot 0 = ball, slots 1-10 = players |
| `player_ids` | `(W, 10)` | NBA player id per slot 1-10 |
| `team_ids` | `(W, 10)` | NBA team id per slot 1-10 |
| `meta` | `(W, 5)` | quarter, clock at start, flipped?, start (ms), clock at end |
| `offense` *(with `--pbp`)* | `(W,)` | 0 = slots 1-5 team has the ball, 1 = slots 6-10 team, -1 = unknown |
| `abs_margin` *(with `--pbp`)* | `(W,)` | absolute score margin at the end of the window |
| `ev_counts` *(with `--pbp`)* | `(W, 9)` | counts of play-by-play event types in the window |
| `actions` *(with `--pbp`)* | `(W, 10, 10)` | per-slot action counts (see below) |

Plus `summary.json` (windows per player) and `player_roster.json` (names, positions, teams).

### Play-by-play context (`--pbp`)

Tracking events and play-by-play events are joined **by period and game clock, not by event id.** Tracking events overlap and each spans about 25 seconds around its play, so a moment belongs to several of them, and matching on event id is unreliable.

- **Timing offset.** On a small sample of shots, the PBP timestamp was a median of about 2.3 seconds after the shooter released the ball, with a wide spread. Shot events (made and missed) are therefore shifted by 2 seconds before matching. This was measured on three games, so treat the constant as approximate.
- **Offense label.** A window's offense is the team of the shot, free throw, or turnover nearest to the window's midpoint (within 12 seconds). In a small check on three games, defenders' average position was closer than the offense's to the basket being attacked in 86% of labeled windows, which is what you would expect if the labels are right.
- **Actions** per player slot: shot attempt, made shot, three-point attempt, assist, rebound, turnover, steal, block, foul committed, free-throw attempt. Dead-ball windows are filtered out earlier, so fouls and free throws are rare in the data.
- Games without PBP rows keep working; they just lack the extra fields.

### Roster and positions

While reading each game, preprocessing also writes `player_roster.json`: player id to name, team, primary position (`G`, `F`, `C`, from the first letter of the label), and the raw label (`G`, `F`, `C`, or a hybrid such as `G-F`, `F-G`, `F-C`, `C-F`). A traded player keeps the team from his most recent game. To build only the roster:

```bash
python preprocess_sportvu.py --raw_dir <game logs> --out_dir processed --roster_only
```

### Preprocessing flags

| Flag | Default | Meaning |
|---|---|---|
| `--raw_dir` | required | folder of `.7z` / `.json` game logs |
| `--out_dir` | required | where the `.npz` files, summary, and roster go |
| `--stride` | 96 | window stride in raw 25 Hz frames (96 = 50% overlap, 192 = no overlap) |
| `--pbp` | none | play-by-play CSV; adds `offense`, `abs_margin`, `ev_counts`, `actions` |
| `--roster_only` | off | only write `player_roster.json` |

Disk use at the default stride is on the order of several GB for the full set (an estimate, not a measurement); `--stride 192` roughly halves it.

---

## Step 2: The model

`model.py` implements a **factorized spatio-temporal Transformer encoder** (`PlayerEncoder`) and the **supervised contrastive loss**.

### Input

Each training sample is a *target-centered view* of one window:

- `feats`: `(11, 64, 16)`, ordered as **target, ball, 4 teammates, 5 opponents**.
- `types`: a role id per entity: `0` target, `1` ball, `2` teammate, `3` opponent, `4` masked (an augmentation).
- `off`: a play-by-play flag per entity: `0` unknown, `1` on offense, `2` on defense (the ball is always `0`).

### Layer by layer

```
feats (B,11,64,16) --Linear(16->D) + LayerNorm--> tokens (B,11,64,D)
      + type embedding  (5 x D)     which role the entity plays
      + offense embedding (3 x D)   which side has the ball
      + time-position embedding (64 x D, shared by all entities)
      |
      v   x4 factorized blocks (pre-LayerNorm, residual around each part)
      |     1. temporal attention : each entity attends over its own 64 frames
      |     2. spatial attention  : each frame attends across its 11 entities
      |     3. MLP                : D -> 4D -> D, GELU, dropout
      v
 slot 0 (the target) -> (B,64,D)
      | attention pooling (one learned query over the 64 frames)
      v
 pooled (B,D) --LayerNorm, Linear, GELU, Linear--> L2-normalize --> z (B,E)   [contrastive loss]
      `-------LayerNorm, Linear, GELU, Linear--> logits (B,8)               [auxiliary loss]
```

- **The three added embeddings.** The type embedding gives each token its role (all four teammates share one vector, so roles are known but identities are not). The offense embedding says which side has the ball. The time-position embedding tells attention the frame index, since attention alone treats a sequence as an unordered set.
- **No identity information.** There is deliberately no per-slot, per-team, or per-player embedding. Reordering the teammates or opponents does not change the output beyond floating-point noise.
- **Factorized attention.** Attending over all 704 tokens at once would cost about 9.4 times more attention pairs than attending over time (64 x 64 per entity) and then over entities (11 x 11 per frame). Both views are covered in every block.
- **Why LayerNorm.** It normalizes each token by itself, so results do not depend on batch composition. That matters because contrastive batches have a special structure (several windows per player) and evaluation uses different batch sizes.
- **Outputs.** The unit-length `z` is what training and retrieval use. The pre-head `pooled` vector is also exported, since it sometimes has nicer geometry.

### Size (default configuration: D=128, 4 blocks, 4 heads, embedding 128)

| Part | Parameters |
|---|---|
| 4 factorized blocks | 1,058,304 |
| Pooling attention | 66,048 |
| Projection head | 33,280 |
| Auxiliary head (8 outputs) | 17,800 |
| Time-position embedding | 8,192 |
| Input projection | 2,432 |
| Type and offense embeddings | 1,024 |
| **Total** | **about 1.19M** (1.17M without the auxiliary head) |

The model is deliberately small. With roughly 630 games, a much larger Transformer is likely to overfit. These counts and shapes come from running the code; whether this particular size is best has not been tested.

### The contrastive loss

Each batch contains **P players x K windows** (default 32 x 4 = 128). Windows of the same player are positives; all other windows in the batch are negatives. For every anchor, the loss is the negative average log-probability of its positives under a softmax over all other samples' cosine similarities divided by a temperature (0.1). Self-pairs are excluded. This is the supervised contrastive loss of Khosla et al.

---

## Step 3: Training

```bash
python train.py --data_dir processed_pbp --roster processed_pbp/player_roster.json \
    --out_dir runs/all --steps 20000
```

### Data splits

Games are sorted by game id (which follows the calendar) and split **70% / 10% / 20%** into train / validation / test, so the test games are **later in the season** than the training games. Windows from one game never appear in two splits.

### Which players are "classes"

A player is a **training class** (a label the model learns to separate) only if, **in the training split**, he has at least `--min_games` games (default 10) and `--min_windows` windows (default 200). With `--positions`, he must also match the position filter. Everyone else:

- never serves as an anchor, positive, or negative,
- still appears on the court as a teammate or opponent in other players' windows,
- still gets an exported vector if he has enough windows overall (`trained_on = False`), but that vector is less reliable because the model was never optimized to separate him.

### The batch sampler

`PKBatchSampler` draws `P` distinct class players, then `K` windows for each, from **different games** whenever the player has enough of them. This forces the model to encode stable traits of a player, not quirks of one game. If fewer than `P` players are eligible, `P` is lowered automatically.

### Augmentation (training only)

- left-right court mirror (50% of samples),
- small Gaussian noise on the features,
- with 50% probability, mask 1-2 non-target, non-ball entities (features zeroed, type set to "masked", offense flag cleared).

### Optimization

AdamW (learning rate 3e-4, weight decay 0.05 on weight matrices only), linear warmup then cosine decay, gradient clipping at 1.0, bfloat16 autocast on CUDA, dropout 0.1.

### Auxiliary loss and the offense input

When the processed data includes play-by-play fields:

- the **on-offense flag** is fed to the model as an input (`--no_offense` turns it off),
- an **auxiliary head** predicts which of 8 actions the target performs in the window, trained with binary cross-entropy weighted by `--aux_weight` (default 0.2; 0 turns it off).

Player ids from play-by-play are never given to the model as input. `--max_margin N` drops windows with an absolute score margin above N (a garbage-time filter).

If the processed data has no play-by-play fields, both features are disabled automatically with a printed message.

### Evaluation

Reported every `--eval_every` steps on validation games, and once on test games with the best-validation checkpoint:

- **Window-level top-1 / top-5:** each held-out window's embedding is compared with a per-player centroid built from training-game windows; the nearest centroid is the prediction.
- **Player-level top-1 / top-5:** the centroid of a player's held-out windows is compared with the training centroids.
- **Chance level** (1 / number of classes) is printed alongside.

### Exported player vectors

At the end, every player with at least `--export_min_windows` windows overall (default 50) gets a vector: the average of up to `--export_windows` (default 400) unit-length window embeddings, renormalized. Two versions are saved: `embeddings` (projection-head output) and `pooled` (pre-head).

### Snapshots and the growth animation

By default, training saves about 40 frames of the evolving space (`--snapshot_every`; 0 disables). Each frame is the centroid of every class player's vector over a fixed set of windows. After training, `animate_embeddings.py` is run automatically to render `embedding_growth.gif`.

---

## Position-specific embedding spaces

You can train a space for one position, such as forwards, so players are compared only with their positional peers:

```bash
python train.py --data_dir processed_pbp --roster processed_pbp/player_roster.json \
    --out_dir runs/forwards --positions F
python train.py ... --positions F,C                      # forwards and centers
python train.py ... --positions F --any_position         # hybrids count for both positions
```

- Position labels come from the logs: `G`, `F`, `C` and hybrids. By default a hybrid counts as its **first** letter (a `G-F` is a guard). `--any_position` counts hybrids as both.
- The filter applies to the training classes, evaluation, and the exported vectors. The other nine players on court remain in every window as context.
- Expect **lower identification accuracy** than the all-position model, because the model can no longer use easy cues like "this is a center." The nearest neighbors it finds should be more informative about style within a position.
- With fewer players eligible, `--P` may be lowered automatically; you may also want a smaller `--min_games`.

`visualize_embeddings.py --positions F` re-projects an existing model's vectors for one position, without retraining.

---

## Step 4: Visualization and clustering

```bash
python visualize_embeddings.py \
    --emb runs/all/player_embeddings.npz \
    --roster processed_pbp/player_roster.json
```

- Projects the vectors to 2-D with **t-SNE** (cosine distance, PCA initialization).
- Runs **k-means** on the 2-D coordinates and colors points by cluster. Marker **shape** is position (circle = guard, triangle = forward, square = center, X = unknown); **hollow** markers are players who were not training classes; marker **size** reflects the number of windows.
- Writes `tsne.png` and `tsne_coords.csv` (coordinates plus cluster id) next to the embeddings file.

Useful options: `--positions F` (fit on one position), `--min_windows` (hide thin players), `--label_top N` (label only the N most-played players), `--which pooled` (use the pre-head vector), `--perplexity`.

> **Read t-SNE plots with care.** Distances between clusters, cluster sizes, and global positions are not meaningful, and t-SNE can show clusters in noise. Clustering here is done on the 2-D coordinates, so it follows the picture's layout and not the full-dimensional vectors, and the number of clusters is fixed at 8 (or fewer when there are fewer players). Judge the space by nearest neighbors in the original vectors and by held-out accuracy, and use the map for exploration.

---

## Step 5: Watching the space grow (animation)

`train.py` ends by rendering `embedding_growth.gif` from the saved snapshots. You can re-render any finished run with different settings without retraining:

```bash
python animate_embeddings.py --run_dir runs/all \
    --roster processed_pbp/player_roster.json \
    --projection pca --fps 12 --label_top 20
```

| Option | Meaning |
|---|---|
| `--projection tsne` (default) | each frame is a t-SNE seeded with the previous frame's layout and then aligned to it, so points glide. Overall scale is normalized, so you see structure forming |
| `--projection pca` | one fixed 2-D view fitted on the final frame is applied to every frame, so you also see the space expand from its untrained start |
| `--smooth N` | in-between frames per saved frame (default 4) |
| `--hold N` | extra frames holding the final layout (default 15) |
| `--save_png` | also write one PNG per saved frame to `frames_png/` |

The projected frames are saved in `snapshots/frames_2d.npz` (coordinates for every frame, steps, losses), so you can plot them yourself.

Notes:
- The animation shows only the training-class players, so its last frame will not match `tsne.png`, which includes everyone exported (different players, different vectors, a different t-SNE run).
- t-SNE layouts can reorganize abruptly over a few frames when structure appears; `pca` is steadier.
- Each snapshot costs a forward pass over about 10 windows per class player.

---

## Using the embeddings

`player_embeddings.npz` contains:

| Key | Shape | Meaning |
|---|---|---|
| `player_ids` | `(n,)` | NBA player ids |
| `embeddings` | `(n, E)` | unit-length projection-head vectors |
| `pooled` | `(n, D)` | unit-length pre-head vectors |
| `n_windows` | `(n,)` | windows used for each player |
| `trained_on` | `(n,)` | whether the player was a training class |

Look up a player and find his nearest neighbors:

```python
import json
import numpy as np

emb = np.load("runs/all/player_embeddings.npz")
roster = json.load(open("processed_pbp/player_roster.json"))
name = lambda pid: roster.get(str(pid), {}).get("name", f"id {pid}")

def vector(query):
    hits = [i for i, p in enumerate(emb["player_ids"]) if query.lower() in name(p).lower()]
    if len(hits) != 1:
        raise ValueError(f"{query!r} matched {[name(emb['player_ids'][i]) for i in hits]}")
    return hits[0]

def similar(query, n=5):
    i = vector(query)
    sims = emb["embeddings"] @ emb["embeddings"][i]        # unit vectors: dot product = cosine
    top = np.argsort(-sims)[1:n + 1]                       # index 0 is the player himself
    return [(name(emb["player_ids"][j]), round(float(sims[j]), 3)) for j in top]

print(similar("Curry"))
```

Guidance:
- Compare players with **cosine similarity**, not Euclidean distance on the t-SNE coordinates.
- Treat vectors with `trained_on == False`, or with few windows, as less reliable.
- Check neighbors for sanity: are they plausible comparisons, or just teammates?

---

## Command-line reference

### `preprocess_sportvu.py`

See [Preprocessing flags](#preprocessing-flags).

### `train.py`

| Flag | Default | Meaning |
|---|---|---|
| `--data_dir` | required | folder of processed `.npz` files |
| `--out_dir` | `runs/exp1` | where results go |
| `--roster` | none | `player_roster.json` (needed for `--positions`; adds names and colors to the animation) |
| `--positions` | all | restrict the player pool, e.g. `F` or `F,C` |
| `--any_position` | off | count hybrids by both positions |
| `--steps` | 6000 | optimizer steps (batches). Training is step-based, not epoch-based |
| `--P`, `--K` | 32, 4 | players per batch, windows per player |
| `--lr`, `--wd`, `--warmup` | 3e-4, 0.05, 300 | learning rate, weight decay, warmup steps |
| `--temp` | 0.1 | contrastive temperature |
| `--d`, `--emb`, `--depth`, `--heads`, `--dropout` | 128, 128, 4, 4, 0.1 | model width, embedding size, blocks, attention heads, dropout |
| `--aux_weight` | 0.2 | weight of the auxiliary action loss (0 = off) |
| `--no_offense` | off | do not feed the on-offense flag |
| `--max_margin` | 0 (off) | drop windows with a larger absolute score margin |
| `--min_games`, `--min_windows` | 10, 200 | thresholds for a player to be a class |
| `--eval_every` | 500 | steps between validation evaluations |
| `--gallery_windows`, `--query_windows` | 100, 100 | windows per player for evaluation |
| `--export_windows`, `--export_min_windows` | 400, 50 | windows per exported vector, minimum to export |
| `--snapshot_every` | -1 (auto, about 40 frames) | steps between animation snapshots (0 = off) |
| `--snapshot_windows` | 10 | windows per player per snapshot |
| `--projection` | `tsne` | projection for the end-of-training animation (`tsne` or `pca`) |
| `--no_animation` | off | keep snapshots but skip rendering the GIF |
| `--workers` | 4 | data-loading processes |
| `--seed` | 0 | random seed |

### `visualize_embeddings.py`

| Flag | Default | Meaning |
|---|---|---|
| `--emb` | required | `player_embeddings.npz` |
| `--roster` | none | `player_roster.json` (or use `--raw_dir` to scan the logs) |
| `--which` | `embeddings` | `embeddings` or `pooled` |
| `--min_windows` | 100 | hide players with fewer windows |
| `--positions`, `--any_position` | all, off | position filter |
| `--perplexity` | 15 | t-SNE perplexity (lowered automatically for small sets) |
| `--label_top` | 0 (label all) | label only the N most-played players |
| `--seed` | 0 | random seed |

### `animate_embeddings.py`

`--run_dir` (required), `--roster`, `--projection`, `--perplexity`, `--fps`, `--smooth`, `--hold`, `--label_top`, `--out`, `--save_png`, `--seed`. See [Step 5](#step-5-watching-the-space-grow-animation).

---

## Output files reference

A training run writes to `--out_dir`:

| File | Contents |
|---|---|
| `best.pt` | checkpoint with the best validation window top-1 (weights, model config, class player ids) |
| `metrics.json` | validation history and final test metrics |
| `player_embeddings.npz` | exported player vectors (see [Using the embeddings](#using-the-embeddings)) |
| `run_info.json` | position filter used and number of classes |
| `snapshots/index.json` | player ids, saved steps, losses |
| `snapshots/step_XXXXXX.npy` | the class players' centroid vectors at one step |
| `snapshots/frames_2d.npz` | the projected 2-D frames used by the animation |
| `embedding_growth.gif` | the growth animation |

`visualize_embeddings.py` adds `tsne.png` and `tsne_coords.csv` next to the embeddings.

---

## Evaluation and suggested experiments

The headline metric is **held-out player retrieval** on later games, but identification accuracy is only a proxy for "do the neighbors make sense." Ways to probe the space more honestly:

1. **Does play-by-play help?** Train twice on the same processed data and compare `test` in `metrics.json`:
   ```bash
   python train.py --data_dir processed_pbp --out_dir runs/pbp      --roster processed_pbp/player_roster.json
   python train.py --data_dir processed_pbp --out_dir runs/baseline --roster processed_pbp/player_roster.json \
       --aux_weight 0 --no_offense
   ```
   Repeat with a few `--seed` values; small differences can be noise.
2. **Compare against a position-and-team baseline.** If a classifier that only knows a player's team and position scores close to the model, the embeddings are mostly encoding context, not individuals.
3. **Look at neighbors, not just accuracy.** Do known comparisons (stretch bigs, pick-and-roll ball handlers, rim runners) land near each other? Are neighbors mostly teammates?
4. **Linear probes.** Fit a simple regressor from embeddings to statistics the model never saw (three-point attempt rate, assist rate, rebound rate). If it predicts them, the space captures style. Do not train on the same statistics you probe.
5. **Split-half consistency.** Embed a player from the first and second halves of the available games separately; the two vectors should be close.
6. **Cluster interpretation.** Check whether clusters are archetypes or just positions or teams (the cluster table in the visualization is a starting point).
7. **Within-position structure.** Train position-specific spaces and compare their neighbors to the all-position model.

---

## Results

Full-scale results have **not** been reported yet. The pipeline has been exercised end to end on subsets (for example, a few dozen games with short runs), which verifies that the code works but says nothing about accuracy. Fill in this table after a full run:

| Run | Classes | Window top-1 | Window top-5 | Player top-1 | Player top-5 | Chance |
|---|---|---|---|---|---|---|
| All positions, with PBP | | | | | | |
| All positions, baseline (no PBP) | | | | | | |
| Forwards only | | | | | | |

Please report the number of games used, the steps trained, and the seed, since results on only ~630 games can vary a lot between runs.

---

## Design decisions

- **Identification as the training task.** It gives plentiful labels without hand-annotating style. The downside is that it rewards *anything* that distinguishes players (team schemes, position, lineup), not only style.
- **Target-centered views.** One forward pass per (window, target) lets the model use a fixed slot convention while staying blind to who the other players are.
- **No identity leakage.** No player id, team id, or slot embedding goes into the model. Play-by-play player ids are used only to build labels for the auxiliary loss, never as inputs.
- **Small model.** About 1.2M parameters, matched to the amount of data available.
- **Chronological splits by game.** Randomly splitting windows would put overlapping windows from the same possession in both train and test and inflate accuracy.
- **Timestamp-based play-by-play join.** Chosen after finding that tracking events overlap and span about 25 seconds.
- **Step-based training.** Because batches are drawn per player (balanced sampling), "epoch" is not well defined; the number of steps is what counts.
- **Training classes only.** Players with little data would add noisy supervision; they are still embedded afterward and flagged.

---

## Limitations and caveats

- **Partial season.** About 630 games, roughly October to late January. Bench players have few windows, and every statement is about 2015-16 only.
- **Only players seen in training are explicitly separated.** Vectors for other players are produced by the same network but are less reliable.
- **Confounds.** Teams run systems, and teammates move similarly, so identification can partly reflect team context. Positions are also correlated with movement. Check for both.
- **Court orientation is a heuristic** (the ball's mean x position) and can fail in transition.
- **Play-by-play timing is approximate.** Shot events are stamped about 2 seconds late, with a wide spread; the 2-second correction was measured on a handful of games and only for shots. The offense label is a nearest-event heuristic.
- **Pairwise relations are learned, not given.** Features are relative to the hoop and the ball only. Distances between the target and each defender must be inferred from absolute positions by the attention layers.
- **No lineup awareness.** Entities have no identity, so the model cannot know who a player's teammates are.
- **Fixed window length** of 64 frames (about 7.7 seconds).
- **t-SNE and k-means** visualizations are exploratory and not evidence of structure by themselves.
- **No determinism guarantee.** Seeds are set, but results can still vary across hardware.
- **Position labels** come from the logs and are coarse (three positions plus hybrids).

---

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Bad7zFile: not a 7z file` during preprocessing | a corrupt download. The game is skipped; re-download that file. |
| `OSError: [Errno 24] Too many open files` | many memory-mapped files. The loader keeps a small cache per worker; if it still happens, raise the limit with `ulimit -n 4096` or lower `--workers`. |
| DataLoader workers crash or hang (especially macOS) | try `--workers 0`. |
| `only N eligible players; lower --min_games / --min_windows or widen --positions` | too few players meet the thresholds, which is common with `--positions` or few games. Lower `--min_games` / `--min_windows`. |
| `NOTE: only N eligible players, so --P is lowered` | informational; the batch uses fewer players. |
| `--positions needs --roster ...` | pass `--roster <processed>/player_roster.json`, written by preprocessing (or rebuild it with `--roster_only`). |
| `names resolved for 0/N players` in visualization | no roster was loaded. Pass `--roster` (or `--raw_dir`). |
| `PBP fields: NOT found` | the data was processed without `--pbp`. Re-run preprocessing with it, or ignore (the extra features turn off automatically). |
| Stale results after re-processing into the same folder | the memory-mapped copies are rebuilt when an `.npz` is newer; if in doubt delete `<data_dir>/mmap/`. |
| Training or the final export is slow on CPU | use a GPU for full runs, or lower `--export_windows`, `--gallery_windows`, `--query_windows`, and the number of snapshots. |
| Animation was skipped | training results are kept. Install `scikit-learn` and `matplotlib`, then run `animate_embeddings.py --run_dir <run>`. |

---

## Roadmap

Ideas, in no particular order:

- relative-position attention bias (distance between entities) in the spatial attention,
- embedding all ten players in a window in one forward pass,
- per-player style rates (three-point attempt rate, assist rate, and so on) as held-out probe targets,
- k-means on the full-dimensional vectors with automatic choice of k,
- Apple-silicon (MPS) support,
- additional seasons if tracking data becomes available.

---

## References

- Khosla et al., *Supervised Contrastive Learning*, NeurIPS 2020.
- Vaswani et al., *Attention Is All You Need*, NeurIPS 2017.
- Ba, Kiros, and Hinton, *Layer Normalization*, 2016.
- Xiong et al., *On Layer Normalization in the Transformer Architecture*, ICML 2020 (pre-LayerNorm).
- Savitzky and Golay, *Smoothing and Differentiation of Data by Simplified Least Squares Procedures*, Analytical Chemistry, 1964.
- van der Maaten and Hinton, *Visualizing Data using t-SNE*, JMLR 2008.

---

## Data attribution, disclaimer, and license

- Tracking logs: community archive [`linouk23/NBA-Player-Movements`](https://github.com/linouk23/NBA-Player-Movements). Play-by-play: [`sumitrodatta/nba-alt-awards`](https://github.com/sumitrodatta/nba-alt-awards). Please credit and follow the terms of those repositories.
- The SportVU data originates from the NBA and its tracking-data vendor and is not included here. **Check the applicable terms before redistributing the data or anything derived from it.**
- This is an independent project and is not affiliated with or endorsed by the NBA or its data providers. "NBA" and "SportVU" are trademarks of their respective owners.
- **License:** not yet chosen. Add a `LICENSE` file before publishing (for example MIT or Apache-2.0).
