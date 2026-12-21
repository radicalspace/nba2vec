"""
visualize_embeddings.py -- 2-D t-SNE of the player embeddings from train.py.

Usage
  pip install numpy scikit-learn matplotlib            (plotly optional, for --html)
  python visualize_embeddings.py --emb runs/exp1/player_embeddings.npz \
      --roster processed_pbp/player_roster.json

--roster is the player_roster.json that preprocess_sportvu.py writes (names, positions, teams).
Alternatively --raw_dir <game logs> scans the logs for it (cached next to the embeddings).
Without either, points are labelled by player id.

Outputs (next to the .npz): tsne.png, tsne_coords.csv, and tsne.html if --html is given.
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans

from preprocess import load_roster_file, position_filter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--roster", default=None, help="player_roster.json")
    ap.add_argument("--raw_dir", default=None, help="game logs; only used to build a roster if --roster is not given")
    ap.add_argument("--which", choices=["embeddings", "pooled"], default="embeddings",
                    help="projection-head output (default) or the pre-head pooled vector")
    ap.add_argument("--min_windows", type=int, default=100, help="hide players with fewer windows")
    ap.add_argument("--positions", default="", help="only show these positions, e.g. F or F,C (re-fits t-SNE on them)")
    ap.add_argument("--any_position", action="store_true", help="count hybrids (G-F) by both positions")
    ap.add_argument("--perplexity", type=float, default=15)
    ap.add_argument("--label_top", type=int, default=0,
                    help="label only this many most-played players (0 = label every player)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    SHAPES = {"G": "o", "F": "^", "C": "s", "?": "X"}
    LABELS = {"G": "Guard", "F": "Forward", "C": "Center", "?": "Unknown"}
    COLORS = ['crimson','coral','goldenrod','forestgreen','lightseagreen','skyblue','mediumpurple','hotpink']

    emb_path = Path(args.emb)
    out = emb_path.parent
    d = np.load(emb_path)
    keep = d["n_windows"] >= args.min_windows
    X, pids = d["embeddings"][keep], d["player_ids"][keep]
    nwin, trained = d["n_windows"][keep], d["trained_on"][keep]
    print(f"{keep.sum()} players (of {len(keep)}) with >= {args.min_windows} windows")

    roster = load_roster_file(args.roster)
    info = [roster.get(str(p), {"name": f"id {p}", "pos": "?", "team": ""}) for p in pids]
    names = [i["name"] for i in info]
    n_named = sum(not n.startswith("id ") for n in names)
    print(f"names resolved for {n_named}/{len(names)} players")
    pos = np.array([i["pos"] if i["pos"] in SHAPES else "?" for i in info])    
    if args.positions:
        allowed = position_filter(roster, args.positions.split(","), args.any_position)
        m = np.isin(pids, list(allowed))
        X, pids, nwin, trained, pos = X[m], pids[m], nwin[m], trained[m], pos[m]
        info = [i for i, k in zip(info, m) if k]
        names = [n for n, k in zip(names, m) if k]
        print(f"position filter {args.positions}: {m.sum()} players")

    perp = min(args.perplexity, (len(X) - 1) / 3)
    Y = TSNE(n_components=2, perplexity=perp, metric="cosine", init="pca",
                learning_rate="auto", random_state=args.seed).fit_transform(X)
    Z = KMeans(n_clusters=8, n_init=10, random_state=args.seed).fit(Y).labels_    
    fig, ax = plt.subplots(figsize=(18, 14))
    size = 25 + 120 * np.sqrt(nwin / nwin.max())
    for i, c in enumerate(COLORS):
        for g, s in SHAPES.items():
            for is_trained in (True, False):
                m = (Z == i) & (pos == g) & (trained == is_trained)
                if not any(m):
                    continue
                ax.scatter(Y[m, 0], Y[m, 1], s=size[m], c=c if is_trained else "none",
                           edgecolors=c, linewidths=1.2, alpha=0.8, marker=s,
                           label= f'Cluster {i+1} / {LABELS[g]} / {'Untrained' if is_trained else 'Trained'}')
    
    to_label = np.argsort(-nwin)[:args.label_top] if args.label_top else range(len(names))
    for i in to_label:
        ax.annotate(names[i], Y[i], fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax.set_title(f"t-SNE of {args.positions} embeddings")
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "tsne.png", dpi=200)
    print(f"saved {out / 'tsne.png'}")

    with open(out / "tsne_coords.csv", "w") as f:
        f.write("player_id,name,pos,team,n_windows,trained_on,x,y\n")
        for i in range(len(pids)):
            f.write(f'{pids[i]},"{names[i]}",{pos[i]},{info[i]["team"]},{nwin[i]},{int(trained[i])},'
                    f"{Y[i, 0]:.4f},{Y[i, 1]:.4f}\n")


if __name__ == "__main__":
    main()