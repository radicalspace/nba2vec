"""
preprocess_sportvu.py  --  Step 0: raw SportVU game logs -> model-ready windows.

For every game it:
  1. loads the .7z / .json log and de-duplicates moments (events overlap),
  2. splits the game into continuous tracking segments (per quarter, no big gaps),
  3. resamples each segment to a uniform 25 Hz grid (raw timestamps are jittery),
  4. smooths positions and gets velocity / acceleration with a Savitzky-Golay filter,
  5. cuts fixed-length windows, keeping only live-play windows with the same
     10 players on court the whole time,
  6. rotates the court so the action always attacks the right-hand basket,
  7. downsamples 25 Hz -> 8.33 Hz and builds 16 features per entity per frame.

Output: one .npz per game with
  feats      (W, 11, T, 16) float16   slot 0 = ball, slots 1..10 = players
                                      (slots 1-5 one team, 6-10 the other)
  player_ids (W, 10) int64            NBA player id for slots 1..10
  team_ids   (W, 10) int64            NBA team id for slots 1..10
  meta       (W, 5)  float64          quarter, clock at start (s), flipped?, start ms, clock at end (s)
  (with --pbp also: offense, abs_margin, ev_counts, actions -- see pbp_context.py)

Features are target-independent, so windows are stored once and the "target"
player is chosen at training time with make_target_view().

Usage:
  pip install numpy scipy py7zr
  python preprocess.py --raw_dir data/2016.NBA.Raw.SportVU.Game.Logs --out_dir processed
"""
import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter
import pandas as pd

# ----------------------------- configuration ------------------------------
COURT_X, COURT_Y = 94.0, 50.0          # feet
HOOP = np.array([88.75, 25.0])         # right-hand basket (all windows are flipped to attack it)
RAW_HZ = 25
STEP = 3                               # 25 Hz / 3 = 8.33 Hz
T = 64                                 # frames per window after downsampling (~7.7 s)
SG_WIN, SG_ORDER = 15, 3               # Savitzky-Golay: 0.6 s window, cubic
MAX_GAP_MS = 500                       # a larger timestamp gap starts a new segment
MIN_CLOCK_FRAC = 0.95                  # game clock must run ~in real time (drops dead balls)

FEATURE_NAMES = [
    "x", "y", "vx", "vy", "speed", "ax", "ay", "sin_heading", "cos_heading",
    "dx_hoop", "dy_hoop", "dist_hoop", "dx_ball", "dy_ball", "dist_ball", "ball_height",
]
MIRROR_Y_IDX = [1, 3, 6, 7, 10, 13]    # features that change sign under a left-right flip
TYPE_IDS = np.array([0, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3])  # target, ball, 4 teammates, 5 opponents


ACTIONS = ["shot_attempt", "made_shot", "three_attempt", "assist", "rebound",
           "turnover", "steal", "block", "foul_committed", "ft_attempt"]
EV_TYPES = [1, 2, 3, 4, 5, 6, 7, 8, 9]   # made FG, missed FG, FT, rebound, turnover, foul, violation, sub, timeout
LAG_S = {1: 2.0, 2: 2.0}                  # PBP stamp minus real action time, seconds (shots only)
ACTOR_TYPES = (1, 2, 3, 5)               # events whose PLAYER1 team had the ball
OFFENSE_MAX_GAP_S = 12.0

_COLS = ["GAME_ID", "EVENTNUM", "EVENTMSGTYPE", "PERIOD", "PCTIMESTRING",
         "PLAYER1_ID", "PLAYER1_TEAM_ID", "PLAYER2_ID", "PLAYER3_ID",
         "SCOREMARGIN", "HOMEDESCRIPTION", "VISITORDESCRIPTION", "NEUTRALDESCRIPTION"]

# ------------------------------- loading ----------------------------------

class GamePBP:
    def __init__(self, g):
        g = g.sort_values("EVENTNUM")
        mm_ss = g["PCTIMESTRING"].str.split(":", expand=True).astype(float)
        clock = (mm_ss[0] * 60 + mm_ss[1]).to_numpy()                 # seconds remaining in period
        self.period = g["PERIOD"].to_numpy(int)
        self.type = g["EVENTMSGTYPE"].to_numpy(int)
        lag = np.array([LAG_S.get(t, 0.0) for t in self.type])
        self.adj_clock = clock + lag                                   # clock at which the action happened
        key = self.period * 10_000 - self.adj_clock                    # monotone "game time" key
        self.order = np.argsort(key, kind="stable")
        self.key = key[self.order]
        self.p1 = np.nan_to_num(g["PLAYER1_ID"].to_numpy(float)).astype(np.int64)[self.order]
        self.p2 = np.nan_to_num(g["PLAYER2_ID"].to_numpy(float)).astype(np.int64)[self.order]
        self.p3 = np.nan_to_num(g["PLAYER3_ID"].to_numpy(float)).astype(np.int64)[self.order]
        self.t1 = np.nan_to_num(g["PLAYER1_TEAM_ID"].to_numpy(float)).astype(np.int64)[self.order]
        self.type = self.type[self.order]
        desc = (g["HOMEDESCRIPTION"].fillna("") + g["VISITORDESCRIPTION"].fillna("")
                + g["NEUTRALDESCRIPTION"].fillna("")).to_numpy()
        self.is3 = np.array(["3PT" in d for d in desc])[self.order]
        m = g["SCOREMARGIN"].replace("TIE", 0)                         # forward-fill: only scoring rows have it
        self.abs_margin = np.abs(pd.to_numeric(m, errors="coerce").ffill().fillna(0)
                                 .to_numpy())[self.order]

def load_game_json(path):
    path = Path(path)
    if path.suffix == ".7z":
        import py7zr
        with tempfile.TemporaryDirectory() as tmp:
            with py7zr.SevenZipFile(path) as z:
                z.extractall(tmp)
            return json.loads(next(Path(tmp).rglob("*.json")).read_text())
    return json.loads(path.read_text())


def extract_moments(game):
    """Return de-duplicated, time-sorted arrays. Entity axis = [players..., ball]."""
    seen = {}
    for ev in game["events"]:
        for q, ts, clock, _shot, _unused, ents in ev["moments"]:
            if clock is None or (q, ts) in seen or len(ents) != 11:
                continue
            seen[(q, ts)] = (clock, ents)
    keys = sorted(seen)                                    # (quarter, timestamp)
    pids = sorted({e[1] for k in keys for e in seen[k][1] if e[0] != -1})
    pidx = {p: i for i, p in enumerate(pids)}
    P, M = len(pids), len(keys)

    pos = np.full((M, P + 1, 2), np.nan)                   # last column = ball
    z = np.zeros(M)
    team_of = np.zeros(P, dtype=np.int64)
    ok = np.ones(M, bool)
    for m, k in enumerate(keys):
        _, ents = seen[k]
        n_ball = 0
        for team, pid, x, y, r in ents:
            if team == -1:
                pos[m, P] = (x, y)
                z[m] = r                                   # for the ball, "radius" is its height
                n_ball += 1
            else:
                pos[m, pidx[pid]] = (x, y)
                team_of[pidx[pid]] = team
        ok[m] = n_ball == 1

    quarter = np.array([k[0] for k in keys])[ok]
    ts = np.array([k[1] for k in keys], dtype=float)[ok]
    clock = np.array([seen[k][0] for k in keys], dtype=float)[ok]
    return pos[ok], z[ok], quarter, ts, clock, np.array(pids), team_of


# ------------------------------ features ----------------------------------
def build_features(p, v, a, zb):
    """p, v, a: (11, T, 2) in ft, ft/s, ft/s^2 (slot 0 = ball, already flipped). zb: (T,) ball height."""
    x, y = p[..., 0], p[..., 1]
    vx, vy = v[..., 0], v[..., 1]
    ax, ay = a[..., 0], a[..., 1]
    spd = np.hypot(vx, vy)
    head = np.arctan2(vy, vx)
    gate = np.clip(spd / 2.0, 0, 1)                        # heading is noise when standing still
    hx, hy = HOOP[0] - x, HOOP[1] - y
    bx, by = x[0:1] - x, y[0:1] - y                        # ball-relative (zeros for the ball itself)
    zf = np.zeros_like(x)
    zf[0] = zb / 10.0
    f = np.stack([
        (x - COURT_X / 2) / (COURT_X / 2), (y - COURT_Y / 2) / (COURT_Y / 2),
        vx / 10, vy / 10, spd / 10, ax / 10, ay / 10,
        gate * np.sin(head), gate * np.cos(head),
        hx / 47, hy / 25, np.hypot(hx, hy) / 47,
        bx / 47, by / 25, np.hypot(bx, by) / 47,
        zf,
    ], axis=-1)
    return np.clip(f, -5, 5).astype(np.float32)


def mirror_lr(feats):
    """Left-right court mirror augmentation, applied directly to stored features."""
    out = feats.copy()
    out[..., MIRROR_Y_IDX] *= -1
    return out


def make_target_view(feats, team_ids, k):
    """
    feats (11, T, F) for one window, team_ids (10,), k in 0..9 = target player.
    Returns (11, T, F) ordered [target, ball, teammates x4, opponents x5] and the type ids.
    """
    mine = team_ids == team_ids[k]
    mates = [i for i in range(10) if mine[i] and i != k]
    opps = [i for i in range(10) if not mine[i]]
    order = [k + 1, 0] + [m + 1 for m in mates] + [o + 1 for o in opps]
    return feats[order], TYPE_IDS

def target_order(team_ids, k):
    """Entity order [target, ball, 4 teammates, 5 opponents] as indices into the stored 11 entities."""
    mine = team_ids == team_ids[k]
    mates = [i for i in range(10) if mine[i] and i != k]
    opps = [i for i in range(10) if not mine[i]]
    return [k + 1, 0] + [m + 1 for m in mates] + [o + 1 for o in opps]

# ------------------------------ windowing ---------------------------------
def process_segment(pos, z, ts, clock, quarter, team_of, stride):
    L = T * STEP
    grid = np.arange(ts[0], ts[-1], 1000.0 / RAW_HZ)
    G, E = len(grid), pos.shape[1]
    P = E - 1
    if G < L:
        return []
    dt = 1.0 / RAW_HZ

    pg = np.zeros((G, E, 2))
    present = np.zeros((G, E), bool)
    for e in range(E):
        ok = ~np.isnan(pos[:, e, 0])
        if ok.sum() < 2:
            continue
        for d in range(2):
            pg[:, e, d] = np.interp(grid, ts[ok], pos[ok, e, d])
        present[:, e] = np.interp(grid, ts, ok.astype(float)) > 0.999
    zg = np.interp(grid, ts, z)
    cg = np.interp(grid, ts, clock)

    ps = savgol_filter(pg, SG_WIN, SG_ORDER, axis=0)
    vel = savgol_filter(pg, SG_WIN, SG_ORDER, deriv=1, delta=dt, axis=0)
    acc = savgol_filter(pg, SG_WIN, SG_ORDER, deriv=2, delta=dt, axis=0)

    out = []
    for s in range(0, G - L + 1, stride):
        pres = present[s:s + L, :P].all(axis=0)
        if pres.sum() != 10:                                # substitution or missing player
            continue
        if cg[s] - cg[s + L - 1] < MIN_CLOCK_FRAC * (L - 1) / RAW_HZ:
            continue                                        # clock stopped: dead ball / free throws
        idx = np.flatnonzero(pres)
        teams = team_of[idx]
        uniq, counts = np.unique(teams, return_counts=True)
        if len(uniq) != 2 or (counts != 5).any():
            continue
        order = idx[np.lexsort((idx, teams))]               # team A (5), then team B (5)
        ent = np.r_[P, order]                               # ball first
        ds = np.arange(s, s + L, STEP)
        p, v, a = (np.transpose(arr[ds][:, ent], (1, 0, 2)) for arr in (ps, vel, acc))
        flip = p[0, :, 0].mean() < COURT_X / 2              # ball mostly in left half -> rotate 180 deg
        if flip:
            p = np.array([COURT_X, COURT_Y]) - p
            v, a = -v, -a
        out.append((build_features(p, v, a, zg[ds]), order, team_of[order],
                    [quarter, cg[s], float(flip), grid[s], cg[s + L - 1]]))
    return out


def process_game(path, out_dir, stride, pbp=None):
    game = load_game_json(path)
    pos, z, quarter, ts, clock, pids, team_of = extract_moments(game)
    if len(ts) < 2:
        return None, Counter()
    breaks = np.flatnonzero((np.diff(quarter) != 0) | (np.diff(ts) > MAX_GAP_MS)) + 1
    starts, ends = np.r_[0, breaks], np.r_[breaks, len(ts)]

    feats, player_ids, team_ids, meta = [], [], [], []
    for a, b in zip(starts, ends):
        if b - a < 2:
            continue
        for f, order, tids, mt in process_segment(pos[a:b], z[a:b], ts[a:b], clock[a:b],
                                                  quarter[a], team_of, stride):
            feats.append(f.astype(np.float16))
            player_ids.append(pids[order])
            team_ids.append(tids)
            meta.append(mt)
    if not feats:
        return game.get("gameid"), Counter()

    game_id = str(game.get("gameid", Path(path).stem))
    arrays = dict(feats=np.stack(feats), player_ids=np.stack(player_ids).astype(np.int64),
                  team_ids=np.stack(team_ids).astype(np.int64), meta=np.array(meta))
    if pbp is not None:
        if game_id in pbp:
            arrays.update(build_window_context(pbp[game_id], arrays["meta"],
                                               arrays["player_ids"], arrays["team_ids"]))
        else:
            print(f"  no PBP rows for game {game_id}")
    np.savez(Path(out_dir) / f"{game_id}.npz", **arrays)
    counts = Counter(int(p) for row in player_ids for p in row)
    return game_id, counts

def load_pbp(path):
    """Read the csv once and return {game_id (str, zero-padded): GamePBP}."""
    df = pd.read_csv(path, dtype={"GAME_ID": str}, usecols=_COLS, low_memory=False)
    return {gid: GamePBP(g) for gid, g in df.groupby("GAME_ID")}


def build_window_context(pbp, meta, player_ids, team_ids):
    """meta rows: [quarter, clock_start, flipped, start_ms, clock_end]; ids are (W, 10)."""
    W = len(meta)
    offense = np.full(W, -1, np.int8)
    margin = np.zeros(W, np.float32)
    ev_counts = np.zeros((W, len(EV_TYPES)), np.float32)
    actions = np.zeros((W, 10, len(ACTIONS)), np.float32)
    for w in range(W):
        q, c_start, _, _, c_end = meta[w]
        k_lo, k_hi = q * 10_000 - c_start, q * 10_000 - c_end        # window in game-time keys
        i0 = np.searchsorted(pbp.key, k_lo, side="left")
        i1 = np.searchsorted(pbp.key, k_hi, side="right")
        idx = np.arange(i0, i1)
        for t, col in zip(EV_TYPES, range(len(EV_TYPES))):
            ev_counts[w, col] = (pbp.type[idx] == t).sum()
        slot_of = {int(p): s for s, p in enumerate(player_ids[w])}

        def add(pid, action, i):
            s = slot_of.get(int(pid))
            if s is not None:
                actions[w, s, ACTIONS.index(action)] += 1

        for i in idx:
            t = pbp.type[i]
            if t in (1, 2):
                add(pbp.p1[i], "shot_attempt", i)
                if pbp.is3[i]:
                    add(pbp.p1[i], "three_attempt", i)
                if t == 1:
                    add(pbp.p1[i], "made_shot", i)
                    add(pbp.p2[i], "assist", i)
                else:
                    add(pbp.p3[i], "block", i)
            elif t == 3:
                add(pbp.p1[i], "ft_attempt", i)
            elif t == 4:
                add(pbp.p1[i], "rebound", i)
            elif t == 5:
                add(pbp.p1[i], "turnover", i)
                add(pbp.p2[i], "steal", i)
            elif t == 6:
                add(pbp.p1[i], "foul_committed", i)

        # offense = team of the shot / FT / turnover nearest the window midpoint (within 12 s)
        k_mid = 0.5 * (k_lo + k_hi)
        near = np.flatnonzero(np.isin(pbp.type, ACTOR_TYPES) & (np.abs(pbp.key - k_mid) <= OFFENSE_MAX_GAP_S))
        if len(near):
            team = pbp.t1[near[np.argmin(np.abs(pbp.key[near] - k_mid))]]
            if team == team_ids[w, 0]:
                offense[w] = 0
            elif team == team_ids[w, 5]:
                offense[w] = 1
        j = np.searchsorted(pbp.key, k_hi, side="right") - 1
        margin[w] = pbp.abs_margin[j] if j >= 0 else 0.0
    return {"offense": offense, "abs_margin": margin, "ev_counts": ev_counts, "actions": actions}

def build_roster(raw_dir, cache='player_roster.json'):
    """Return {str(player_id): {name, pos, pos_raw, team}} (latest game wins for traded players)."""
    if cache is not None and Path(cache).exists():
        roster = json.loads(Path(cache).read_text())
        if roster:
            return roster
    if raw_dir is None:
        return {}
    roster, errors = {}, []
    files = sorted(list(Path(raw_dir).glob("*.7z")) + list(Path(raw_dir).glob("*.json")))
    if not files:
        print(f"WARNING: no .7z/.json files found in {raw_dir}")
    for i, f in enumerate(files, 1):
        try:
            ev = load_game_json(f)["events"][0]
            for side in ("home", "visitor"):
                for p in ev[side]["players"]:
                    raw = p.get("position") or "?"
                    roster[str(p["playerid"])] = {
                        "name": f'{p["firstname"]} {p["lastname"]}',
                        "pos": raw.split("-")[0][:1] or "?",
                        "pos_raw": raw,
                        "team": ev[side].get("abbreviation", ""),
                    }
        except Exception as exc:
            errors.append((f.name, repr(exc)))
        if i % 100 == 0:
            print(f"  roster scan {i}/{len(files)}")
    if errors:
        print(f"WARNING: could not read {len(errors)}/{len(files)} game files; first error: {errors[0]}")
        if any("py7zr" in e[1] for e in errors):
            print("         -> run: pip install py7zr")
    if roster and cache is not None:                    # never cache an empty roster
        Path(cache).write_text(json.dumps(roster))
    return roster


def load_roster_file(path):
    return json.loads(Path(path).read_text())


def position_filter(roster, tokens, any_position=False):
    """
    Set of player ids whose position matches one of `tokens` (e.g. ["F"] or ["F", "C"] or ["G-F"]).
    Default: match the primary position or the exact raw label.
    any_position=True: also match hybrids on their secondary position (a G-F counts as a G and an F).
    """
    tokens = {t.strip().upper() for t in tokens if t.strip()}
    out = set()
    for pid, r in roster.items():
        raw = r.get("pos_raw", r.get("pos", "?"))
        parts = set(raw.split("-")) if any_position else {r.get("pos", "?")}
        if parts & tokens or raw in tokens:
            out.add(int(pid))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--stride", type=int, default=96,
                    help="window stride in raw 25 Hz frames (96 = 50%% overlap; 192 = none)")
    ap.add_argument("--pbp", default="./2015-16_pbp.csv", help="2015-16 play-by-play csv (see pbp_context.py)")
    args = ap.parse_args()

    pbp = load_pbp(args.pbp)
    print(f"loaded PBP for {len(pbp)} games")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(list(Path(args.raw_dir).glob("*.7z")) + list(Path(args.raw_dir).glob("*.json")))
    total, per_player = 0, Counter()
    for i, f in enumerate(files, 1):
        try:
            gid, counts = process_game(f, out_dir, args.stride, pbp)
        except Exception as exc:                            # keep going on a corrupt game
            print(f"[{i}/{len(files)}] {f.name}: FAILED ({exc!r})")
            continue
        n = sum(counts.values()) // 10
        total += n
        per_player.update(counts)
        print(f"[{i}/{len(files)}] {f.name}: {n} windows")
    (out_dir / "summary.json").write_text(json.dumps(
        {"total_windows": total, "windows_per_player": dict(per_player.most_common())}, indent=1))
    build_roster(args.raw_dir)
    print(f"done: {total} windows, {len(per_player)} players")


if __name__ == "__main__":
    main()