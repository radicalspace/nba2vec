"""
roster.py -- player id -> name / position / team, read from the SportVU game logs.

Build the roster once (scans every game log, takes a few minutes):
  python roster.py --raw_dir NBA-Player-Movements/data/2016.NBA.Raw.SportVU.Game.Logs --out player_roster.json

Position labels in the logs are G, F, C and hybrids (G-F, F-G, F-C, C-F).
  pos      primary position = first letter (G-F -> G)
  pos_raw  the label exactly as in the logs
"""
import argparse
import json
from collections import Counter
from pathlib import Path


def build_roster(raw_dir, cache=None):
    """Return {str(player_id): {name, pos, pos_raw, team}} (latest game wins for traded players)."""
    if cache is not None and Path(cache).exists():
        roster = json.loads(Path(cache).read_text())
        if roster:
            return roster
    if raw_dir is None:
        return {}
    from preprocess import load_game_json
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True)
    ap.add_argument("--out", default="player_roster.json")
    args = ap.parse_args()
    roster = build_roster(args.raw_dir, args.out)
    print(f"{len(roster)} players -> {args.out}")
    print("by primary position:", dict(Counter(r["pos"] for r in roster.values())))
    print("by raw label:", dict(Counter(r["pos_raw"] for r in roster.values())))
