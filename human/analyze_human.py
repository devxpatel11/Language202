"""Human labels against the gold labels and the models, on the same first 100 items. Reads human/labels/<cell>_<initials>.csv and writes results/tables/human.csv."""
import sys; from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/"src"))
from stats import *; from itertools import combinations
def kappa(a, b): po = np.mean(a == b); pe = sum(np.mean(a == k)*np.mean(b == k) for k in set(a) | set(b)); return (po-pe)/(1-pe) if pe < 1 else np.nan
def table(folder):
    F = pd.concat([pd.read_csv(f) for f in sorted(Path(folder).glob("*.csv"))]) if list(Path(folder).glob("*.csv")) else None; R = []
    if F is None: return None
    F = F.drop_duplicates(["who", "cell", "i"], keep="last"); F["who"] = F.who.astype(str)
    for cell, d in F.groupby("cell"):
        y = y_of(cell)[:100]; P = {w: g.set_index("i").reindex(range(100)) for w, g in d.groupby("who") if g.i.nunique() == 100}
        for w, g in P.items():
            c = g.choice.values.astype(int); R.append(dict(cell=cell, who=w, accuracy=np.mean(c == y), kappa_gold=kappa(c, y), second_fits=g.two.mean(), median_seconds=g.seconds.median(), n=100))
        for a, b in combinations(sorted(P), 2): x, z = (P[k].choice.values.astype(int) for k in (a, b)); R.append(dict(cell=cell, who=f"{a} and {b}", accuracy=np.nan, kappa_pair=kappa(x, z), agree=np.mean(x == z), both_against_gold=np.mean((x == z) & (x != y)), n=100))
    return pd.DataFrame(R)
if __name__ == "__main__":
    R = table(ROOT/"human/labels")
    if R is None or not len(R): raise SystemExit("No complete files in human/labels yet.")
    R.to_csv(RESULTS/"tables/human.csv", index=False); print(R.round(3).to_string())
