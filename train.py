"""
train.py -- trains the player-embedding model with supervised contrastive loss.

Pipeline
  processed/*.npz (from preprocess_sportvu.py)
    -> chronological split by game id (train / val / test)
    -> P x K batch sampler (K windows per player, each from a different game)
    -> PlayerEncoder + SupCon
    -> held-out evaluation: window- and player-level retrieval against train-game centroids
    -> export of one embedding vector per player

Usage
  python train.py --data_dir processed --out_dir runs/exp1
"""
import argparse
import json
import math
from contextlib import nullcontext
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from model import PlayerEncoder, supcon_loss
from preprocess import TYPE_IDS, build_roster, load_roster_file, position_filter, mirror_lr, target_order

N_AUX = 8

# ------------------------------- data index --------------------------------
def prepare(data_dir):
    """Convert each game's feats to a memory-mappable .npy (once) and load the small id arrays."""
    data_dir = Path(data_dir)
    mm = data_dir / "mmap"
    mm.mkdir(exist_ok=True)
    games = []
    for f in sorted(data_dir.glob("*.npz")):            # zero-padded game ids sort chronologically
        z = np.load(f)
        fp = mm / f"{f.stem}.feats.npy"
        if not fp.exists() or fp.stat().st_mtime < f.stat().st_mtime:   # missing or stale
            np.save(fp, z["feats"])
        games.append(dict(gid=f.stem, path=str(fp), pids=z["player_ids"], tids=z["team_ids"],
                          offense=z["offense"] if "offense" in z.files else None,
                          margin=z["abs_margin"] if "abs_margin" in z.files else None,
                          actions=z["actions"] if "actions" in z.files else None))
    return games


def build_occurrence(games, idxs, max_margin=0):
    """pid -> {game_idx: int array (n, 2) of (window, slot)} for the given games.
    max_margin > 0 drops windows where the score margin exceeds it (needs --pbp data)."""
    occ = {}
    for g in idxs:
        pids = games[g]["pids"]
        W = len(pids)
        flat = pids.ravel()
        win = np.repeat(np.arange(W), 10)
        slot = np.tile(np.arange(10), W)
        if max_margin and games[g]["margin"] is not None:
            keep = np.repeat(games[g]["margin"] <= max_margin, 10)
            flat, win, slot = flat[keep], win[keep], slot[keep]
        if len(flat) == 0:
            continue
        order = np.argsort(flat, kind="stable")
        cuts = np.flatnonzero(np.diff(flat[order])) + 1
        for chunk in np.split(order, cuts):
            occ.setdefault(int(flat[chunk[0]]), {})[g] = np.stack([win[chunk], slot[chunk]], 1)
    return occ


def eligible_players(occ, min_games, min_windows, allowed=None):
    """Players with enough training data; `allowed` (a set of ids) restricts the pool, e.g. by position."""
    return sorted(p for p, d in occ.items()
                  if (allowed is None or p in allowed)
                  and len(d) >= min_games and sum(len(v) for v in d.values()) >= min_windows)


def sample_items(occ, players, rng, n_per_player, labels):
    """Random (game, window, slot, label) items per player, drawn uniformly over all their windows."""
    items = []
    for pid in players:
        rows = np.concatenate([np.column_stack([np.full(len(v), g), v]) for g, v in occ.get(pid, {}).items()]
                              ) if pid in occ else np.zeros((0, 3), int)
        if len(rows) == 0:
            continue
        pick = rng.choice(len(rows), min(n_per_player, len(rows)), replace=False)
        items += [(int(g), int(w), int(s), labels[pid]) for g, w, s in rows[pick]]
    return items


class PKBatchSampler:
    """Each batch: P distinct players x K windows, every window from a different game when possible."""

    def __init__(self, occ, players, cls, P, K, steps, seed=0):
        self.occ, self.players, self.cls = occ, players, cls
        self.P, self.K, self.steps, self.seed = P, K, steps, seed

    def __len__(self):
        return self.steps

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        for _ in range(self.steps):
            batch = []
            for pid in rng.choice(self.players, self.P, replace=False):
                games = list(self.occ[pid])
                for g in rng.choice(games, self.K, replace=len(games) < self.K):
                    rows = self.occ[pid][int(g)]
                    w, s = rows[rng.integers(len(rows))]
                    batch.append((int(g), int(w), int(s), self.cls[int(pid)]))
            yield batch


class WindowDataset(Dataset):
    """Indexed by (game, window, slot, label) tuples. Builds the target-centred view + augmentation."""

    def __init__(self, games, train, use_offense=False, use_aux=False):
        self.games, self.train = games, train
        self.use_offense, self.use_aux = use_offense, use_aux
        self._mm, self._rng = OrderedDict(), None

    def _feats(self, g, max_open=16):
        # Every open memmap holds a file descriptor, so keep only a few per worker (LRU).
        if g in self._mm:
            self._mm.move_to_end(g)
            return self._mm[g]
        mm = np.load(self.games[g]["path"], mmap_mode="r")
        self._mm[g] = mm
        while len(self._mm) > max_open:
            self._mm.popitem(last=False)            # dropping the reference closes the mapping
        return mm

    def __getitem__(self, item):
        g, w, s, label = item
        gm = self.games[g]
        order = target_order(gm["tids"][w], s)
        view = np.asarray(self._feats(g)[w], dtype=np.float32)[order]
        types = TYPE_IDS.copy()
        off = np.zeros(11, dtype=np.int64)                          # 0 unknown / 1 offense / 2 defense
        if self.use_offense and gm["offense"][w] >= 0:
            player = np.array(order) - 1                            # -1 for the ball
            side = (player >= 5).astype(int)                        # 0 = slots 1-5 team, 1 = slots 6-10 team
            off = np.where(player < 0, 0, np.where(side == gm["offense"][w], 1, 2)).astype(np.int64)
        act = (gm["actions"][w, s, :N_AUX] > 0).astype(np.float32) if self.use_aux else np.zeros(N_AUX, np.float32)
        if self.train:
            if self._rng is None:
                self._rng = np.random.default_rng(torch.initial_seed() % 2**32)
            r = self._rng
            if r.random() < 0.5:
                view = mirror_lr(view)                              # left-right court flip
            view = view + r.normal(0, 0.01, view.shape).astype(np.float32)
            if r.random() < 0.5:                                    # mask 1-2 non-target, non-ball entities
                drop = r.choice(np.arange(2, 11), r.integers(1, 3), replace=False)
                view[drop], types[drop], off[drop] = 0.0, 4, 0
        return (torch.from_numpy(view), torch.from_numpy(types).long(), torch.from_numpy(off),
                label, torch.from_numpy(act))

    def __len__(self):
        return 0


class ItemList(Dataset):
    def __init__(self, ds, items):
        self.ds, self.items = ds, items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.ds[self.items[i]]


@torch.no_grad()
def embed(model, ds, items, device, workers, bs=256):
    model.eval()
    zs, ps, ys = [], [], []
    for x, t, off, y, _ in DataLoader(ItemList(ds, items), batch_size=bs, num_workers=workers):
        z, p, _ = model(x.to(device), t.to(device), off.to(device), return_pooled=True, return_aux=True)
        zs.append(z.float().cpu()); ps.append(p.float().cpu()); ys.append(y)
    return torch.cat(zs), torch.cat(ps), torch.cat(ys)


def centroids(z, y, n):
    c = torch.zeros(n, z.size(1)).index_add_(0, y, z)
    return F.normalize(c, dim=1), torch.bincount(y, minlength=n)

@torch.no_grad()
def export_embeddings(model, ds, games, train_players, device, out_path):
    occ = build_occurrence(games, range(len(games)))
    pids = sorted(p for p, d in occ.items() if sum(len(v) for v in d.values()) >= 50)
    lab = {p: i for i, p in enumerate(pids)}
    items = sample_items(occ, pids, np.random.default_rng(0), 400, lab)
    z, pooled, y = embed(model, ds, items, device, 0)
    Z, _ = centroids(z, y, len(pids))
    Pp = F.normalize(torch.zeros(len(pids), pooled.size(1)).index_add_(0, y, F.normalize(pooled, dim=1)), dim=1)
    np.savez(out_path, player_ids=np.array(pids), embeddings=Z.numpy(), pooled=Pp.numpy(),
             n_windows=np.bincount(y.numpy(), minlength=len(pids)),
             trained_on=np.isin(pids, train_players))


def evaluate(model, ds, gallery_items, query_items, n_cls, device, workers):
    zg, _, yg = embed(model, ds, gallery_items, device, workers)
    zq, _, yq = embed(model, ds, query_items, device, workers)
    C, _ = centroids(zg, yg, n_cls)                       # per-player centroid from TRAIN games
    top = (zq @ C.T).topk(min(5, n_cls), dim=1).indices
    out = {"win_top1": (top[:, 0] == yq).float().mean().item(),
           "win_top5": (top == yq[:, None]).any(1).float().mean().item()}
    H, cnt = centroids(zq, yq, n_cls)                     # per-player centroid from HELD-OUT games
    present = torch.nonzero(cnt > 0).squeeze(1)
    top = (H[present] @ C.T).topk(min(5, n_cls), dim=1).indices
    out["player_top1"] = (top[:, 0] == present).float().mean().item()
    out["player_top5"] = (top == present[:, None]).any(1).float().mean().item()
    out["chance"] = 1.0 / n_cls
    return out


def save_snapshot(model, ds, items, players, step, loss, snap_dir, device):
    """Save one frame of the evolving embedding space: a (n_players, E) matrix of unit-length
    player centroids for a FIXED set of windows, plus index.json listing all frames so far."""
    z, _, y = embed(model, ds, items, device, workers=0)
    C, _ = centroids(z, y, len(players))
    np.save(snap_dir / f"step_{step:06d}.npy", C.numpy().astype(np.float32))
    path = snap_dir / "index.json"
    idx = json.loads(path.read_text()) if path.exists() else \
        {"player_ids": [int(p) for p in players], "steps": [], "losses": []}
    idx["steps"].append(int(step))
    idx["losses"].append(None if loss is None else float(loss))
    tmp = path.with_suffix(".tmp")                       # atomic write so a live reader never sees half a file
    tmp.write_text(json.dumps(idx))
    tmp.replace(path)


# -------------------------------- training ---------------------------------
data_dir = "train"
out_dir = "runs/exp3"
steps = 6000
P = 32
K = 4
lr = 3e-4
wd = 0.05
warmup = 300
temp = 0.1
aux_weight = 0.2
max_margin = 0
d = 128
emb = 128
depth = 4
heads = 4
dropout = 0.1
positions = ""
roster = ""
any_position = False
no_offense = True
min_games = 10
min_windows = 200
eval_every = 500
gallery_windows = 100
query_windows = 100
snapshot_every = -1
snapshot_windows = 10
projection = 'tsne'
no_animation = True
workers = 0
seed = 0

torch.manual_seed(seed)
out = Path(out_dir)
out.mkdir(parents=True, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

games = prepare(data_dir)
n = len(games)
tr, va, te = range(0, int(.7 * n)), range(int(.7 * n), int(.8 * n)), range(int(.8 * n), n)
has_pbp = all(g["offense"] is not None for g in games)
use_offense = has_pbp and not no_offense
use_aux = has_pbp and aux_weight > 0
print(f"PBP fields: {'found' if has_pbp else 'NOT found (run preprocess with --pbp)'} | "
        f"offense input {'on' if use_offense else 'off'} | "
        f"aux loss {'on, weight %.2f' % aux_weight if use_aux else 'off'} | "
        f"max_margin {max_margin or 'off'}")
occ_tr = build_occurrence(games, tr, max_margin)
allowed = None
if positions:
    if not roster or not Path(roster).exists():
        raise SystemExit("--positions needs --roster. Build one with: "
                            "python roster.py --raw_dir <game logs> --out player_roster.json")
    roster = load_roster_file(roster)
    if any_position and not any("pos_raw" in r for r in roster.values()):
        print("WARNING: roster has no pos_raw (built by an older script); --any_position is ignored. "
                "Rebuild it with roster.py.")
    tokens = positions.split(",")
    allowed = position_filter(roster, tokens, any_position)
    print(f"position filter {tokens}{' (any_position)' if any_position else ''}: "
            f"{len(allowed)} players in the roster match")
    unknown = [p for p in occ_tr if str(p) not in roster]
    if unknown:
        print(f"WARNING: {len(unknown)} players in the data are missing from the roster and are excluded")
players = eligible_players(occ_tr, min_games, min_windows, allowed)
cls = {p: i for i, p in enumerate(players)}
if len(players) < P:
    print(f"NOTE: only {len(players)} eligible players, so --P is lowered from {P} to {len(players)}")
    P = len(players)
print(f"{n} games (train {len(tr)} / val {len(va)} / test {len(te)}), {len(players)} player classes")

rng = np.random.default_rng(seed)
gallery = sample_items(occ_tr, players, rng, gallery_windows, cls)
val_q = sample_items(build_occurrence(games, va, max_margin), players, rng, query_windows, cls)
test_q = sample_items(build_occurrence(games, te, max_margin), players, rng, query_windows, cls)

T, Fdim = np.load(games[0]["path"], mmap_mode="r").shape[2:]
cfg = dict(in_feats=int(Fdim), T=int(T), d=d, emb=emb, depth=depth,
            heads=heads, p=dropout, n_aux=N_AUX if use_aux else 0)
model = PlayerEncoder(**cfg).to(device)
print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters on {device}")

decay = [p for p in model.parameters() if p.ndim >= 2]
no_decay = [p for p in model.parameters() if p.ndim < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": wd},
                            {"params": no_decay, "weight_decay": 0.0}], lr=lr)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warmup, 0.5 * (
    1 + math.cos(math.pi * min(1.0, s / steps)))))
amp = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()

ds_train = WindowDataset(games, True, use_offense, use_aux)
ds_eval = WindowDataset(games, False, use_offense, use_aux)
sampler = PKBatchSampler(occ_tr, players, cls, P, K, steps, seed)
loader = DataLoader(ds_train, batch_sampler=sampler, num_workers=workers, pin_memory=device == "cuda")

if snapshot_every < 0:
    snapshot_every = max(1, steps // 40)
snap_dir, snap_items = out / "snapshots", None
if snapshot_every:
    snap_dir.mkdir(exist_ok=True)
    print(f"snapshots: every {snapshot_every} steps (~{steps // snapshot_every + 1} frames, "
            f"{snapshot_windows} windows per player) -> {snap_dir}")
    snap_items = sample_items(occ_tr, players, np.random.default_rng(1), snapshot_windows, cls)
    save_snapshot(model, ds_eval, snap_items, players, 0, None, snap_dir, device)   # untrained starting point

best, log = -1.0, []
for step, (x, t, off, y, act) in enumerate(loader, 1):
    model.train()
    with amp:
        z, _, aux_logits = model(x.to(device), t.to(device), off.to(device), return_pooled=True, return_aux=True)
    con = supcon_loss(z, y.to(device), temp)
    aux = (F.binary_cross_entropy_with_logits(aux_logits.float(), act.to(device))
            if use_aux else torch.zeros((), device=device))
    loss = con + aux_weight * aux if use_aux else con
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    if step % 50 == 0:
        print(f"step {step}/{steps}  loss {loss.item():.4f} (contrastive {con.item():.4f}, "
                f"aux {aux.item():.4f})  lr {sched.get_last_lr()[0]:.2e}")
    if snap_items is not None and (step % snapshot_every == 0 or step == steps):
        save_snapshot(model, ds_eval, snap_items, players, step, loss.item(), snap_dir, device)
    if step % eval_every == 0 or step == steps:
        m = evaluate(model, ds_eval, gallery, val_q, len(players), device, min(workers, 4))
        log.append({"step": step, "loss": loss.item(), **m})
        print(f"  VAL window top1 {m['win_top1']:.3f} top5 {m['win_top5']:.3f} | "
                f"player top1 {m['player_top1']:.3f} top5 {m['player_top5']:.3f} | chance {m['chance']:.3f}")
        if m["win_top1"] > best:
            best = m["win_top1"]
            torch.save({"model": model.state_dict(), "cfg": cfg, "players": players}, out / "best.pt")

ckpt = torch.load(out / "best.pt", map_location=device)
model.load_state_dict(ckpt["model"])
test = evaluate(model, ds_eval, gallery, test_q, len(players), device, min(workers, 4))
print("TEST (best val checkpoint):", json.dumps(test, indent=1))
(out / "metrics.json").write_text(json.dumps({"val_log": log, "test": test}, indent=1))
export_embeddings(model, ds_eval, games, players, device, out / "player_embeddings.npz")
print(f"saved {out/'player_embeddings.npz'}")


# -------------------------------- training ---------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", default="runs/exp1")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--P", type=int, default=32)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--temp", type=float, default=0.1)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--emb", type=int, default=128)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--min_games", type=int, default=10, help="min train games for a player to be a class")
    ap.add_argument("--min_windows", type=int, default=200)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--gallery_windows", type=int, default=100)
    ap.add_argument("--query_windows", type=int, default=100)
    ap.add_argument("--export_windows", type=int, default=400)
    ap.add_argument("--export_min_windows", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    games = prepare(args.data_dir)
    n = len(games)
    tr, va, te = range(0, int(.7 * n)), range(int(.7 * n), int(.8 * n)), range(int(.8 * n), n)
    occ_tr = build_occurrence(games, tr)
    players = eligible_players(occ_tr, args.min_games, args.min_windows)
    cls = {p: i for i, p in enumerate(players)}
    if len(players) < args.P:
        raise SystemExit(f"only {len(players)} eligible players but --P={args.P}; lower --P or --min_games")
    print(f"{n} games (train {len(tr)} / val {len(va)} / test {len(te)}), {len(players)} player classes")

    rng = np.random.default_rng(args.seed)
    gallery = sample_items(occ_tr, players, rng, args.gallery_windows, cls)
    val_q = sample_items(build_occurrence(games, va), players, rng, args.query_windows, cls)
    test_q = sample_items(build_occurrence(games, te), players, rng, args.query_windows, cls)

    T, Fdim = np.load(games[0]["path"], mmap_mode="r").shape[2:]
    cfg = dict(in_feats=int(Fdim), T=int(T), d=args.d, emb=args.emb, depth=args.depth,
               heads=args.heads, p=args.dropout)
    model = PlayerEncoder(**cfg).to(device)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters on {device}")

    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / args.warmup, 0.5 * (
        1 + math.cos(math.pi * min(1.0, s / args.steps)))))
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()

    ds_train, ds_eval = WindowDataset(games, True), WindowDataset(games, False)
    sampler = PKBatchSampler(occ_tr, players, cls, args.P, args.K, args.steps, args.seed)
    loader = DataLoader(ds_train, batch_sampler=sampler, num_workers=args.workers, pin_memory=device == "cuda")

    best, log = -1.0, []
    for step, (x, t, y) in enumerate(loader, 1):
        model.train()
        with amp:
            z = model(x.to(device), t.to(device))
        loss = supcon_loss(z, y.to(device), args.temp)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 50 == 0:
            print(f"step {step}/{args.steps}  loss {loss.item():.4f}  lr {sched.get_last_lr()[0]:.2e}")
        if step % args.eval_every == 0 or step == args.steps:
            m = evaluate(model, ds_eval, gallery, val_q, len(players), device, min(args.workers, 4))
            log.append({"step": step, "loss": loss.item(), **m})
            print(f"  VAL window top1 {m['win_top1']:.3f} top5 {m['win_top5']:.3f} | "
                  f"player top1 {m['player_top1']:.3f} top5 {m['player_top5']:.3f} | chance {m['chance']:.3f}")
            if m["win_top1"] > best:
                best = m["win_top1"]
                torch.save({"model": model.state_dict(), "cfg": cfg, "players": players}, out / "best.pt")

    ckpt = torch.load(out / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    test = evaluate(model, ds_eval, gallery, test_q, len(players), device, min(args.workers, 4))
    print("TEST (best val checkpoint):", json.dumps(test, indent=1))
    (out / "metrics.json").write_text(json.dumps({"val_log": log, "test": test}, indent=1))
    export_embeddings(model, ds_eval, games, players, args, device, out / "player_embeddings.npz")
    print(f"saved {out/'player_embeddings.npz'}")


if __name__ == "__main__":
    main()