import json
import numpy as np
from preprocess import position_filter

save = "runs/exp4/exp_2_player_embeddings.npz"
positions = "G"
roster = "player_roster.json"
any_position = False

d = np.load(save)
roster = json.load(open(roster))
allowed = position_filter(roster, positions.split(","), any_position)
id_to_name = {int(k): roster[str(k)]["name"] for k in allowed}
def find_id(query):
    """Case-insensitive substring match on the player's name."""
    hits = [pid for pid, n in id_to_name.items() if query.lower() in n.lower()]
    if len(hits) != 1:
        raise ValueError(f"{query!r} matched {[id_to_name[h] for h in hits]}")
    return hits[0]

def vec(query, which="embeddings"):
    pid = find_id(query)
    rows = np.flatnonzero(d["player_ids"] == pid)
    if len(rows) == 0:
        raise ValueError(f"{id_to_name[pid]} isn't in the file (too few windows)")
    return d[which][rows[0]]

def similar(v, n=10,include_top=False):
    sims = d["embeddings"] @ v
    top = np.argsort(-sims)[0 if include_top else 1:n + 1]
    return [(id_to_name.get(int(d["player_ids"][j]), int(d["player_ids"][j])), round(float(sims[j]), 10))
            for j in top]

v1 = vec("Lou Williams")
print(similar(v1))

v2 = vec("Damian Lillard")
print(similar(v2))

v3 = (v1+v2)/np.sqrt((v1+v2)@(v1+v2).T)
print(v1@v2)

print(similar(v3,include_top=True))
