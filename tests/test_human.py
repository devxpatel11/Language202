"""Human-label analysis on made-up answers with known results."""
import sys, numpy as np, pandas as pd, pytest; from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT/"src"), str(ROOT/"human")]
import analyze_human as A
def test_kappa(): a = np.array([0]*25+[1]*25); assert A.kappa(a, a) == 1 and abs(A.kappa(a, np.tile([0, 1], 25))) < .05 and abs(A.kappa(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]))-.5) < 1e-9
@pytest.mark.skipif(not (ROOT/"data/splits/hi-news.test.csv").exists(), reason="corpus not downloaded")
def test_table(tmp_path):
    y = A.y_of("hi-news")[:100]; f = lambda w, c: pd.DataFrame(dict(who=w, cell="hi-news", i=range(100), choice=c, two=0, seconds=5., order=range(100))).to_csv(tmp_path/f"hi-news_{w}.csv", index=False)
    z = y.copy(); z[:20] = (z[:20]+1) % 11; f("AA", y); f("BB", z); R = A.table(tmp_path).set_index("who"); assert R.accuracy["AA"] == 1 and abs(R.accuracy["BB"]-.8) < 1e-9 and abs(R.agree["AA and BB"]-.8) < 1e-9 and R.both_against_gold["AA and BB"] == 0
