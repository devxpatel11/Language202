"""Does the 95% bootstrap interval for n* contain the true value 95% of the time? Simulation with a known power-law curve.
Correct/incorrect answers of all systems share an item-difficulty factor (Gaussian copula, correlation 0.5); each training draw shifts the true accuracy by a normal seed effect."""
import sys; from scipy.stats import norm; from stats import *
g = np.random.default_rng(SEED+9); R = []; RHO = .5; PLAIN = "--plain" in sys.argv      # --plain: resample all S draws, as in the uncorrected bootstrap
plain = lambda S, rows: np.vstack([np.full(S, 1/S), g.multinomial(S, np.full(S, 1/S), size=rows-1)/S])
def run(name, a, b, c, pL, ns, S, sd, m, sims=600, boots=500):
    ns = np.array(ns); p = a-b*ns**(-c); true = (b/(a-pL+MARGIN))**(1/c); hit, wid, est = 0, [], []; under = 0
    for _ in range(sims):
        z = g.normal(size=(m, 1))*np.sqrt(RHO); q = [norm.ppf(np.clip(pi+g.normal(0, si, S[k]), .01, .99)) for k, (pi, si) in enumerate(zip(p, sd))]
        X = [((z+g.normal(size=(m, S[k]))*np.sqrt(1-RHO)) < q[k]).astype(np.float32) for k in range(len(ns))]; L = ((z[:, 0]+g.normal(size=m)*np.sqrt(1-RHO)) < norm.ppf(pL)).astype(np.float32)
        W = np.vstack([np.ones(m), g.multinomial(m, np.full(m, 1/m), size=boots)]).astype(np.float32)/m; C = np.empty((boots+1, len(ns)))
        for k in range(len(ns)): F = W @ X[k]; C[:, k] = (F*(plain(S[k], len(F)) if PLAIN else seed_weights(S[k], len(F), g))).sum(1)
        x = crossing(list(ns), C, W @ L-MARGIN); lo, hi = np.quantile(x[1:], [.025, .975], method="nearest"); hit += lo <= true <= hi; under += hi < true; est.append(x[0]); wid.append(np.log2(hi/lo) if np.isfinite(hi) else np.nan)
    e = np.log2(np.array(est)); f = np.isfinite(e); r = dict(setting=name, true_nstar=true, items=m, draws="/".join(map(str, S)), coverage=hit/sims, too_low=under/sims, too_high=1-(hit+under)/sims, median_bias_log2=np.median(e)-np.log2(true), sd_log2=e[f].std(), median_width_log2=np.nanmedian(wid), never_reached=1-f.mean()); R.append(r); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
sdf = [.045, .04, .035, .03, .022, .017, .013, .010, .008]; T1 = [20]*6+[10]*2+[5]; SD = {16: .063, 32: .061, 64: .044, 128: .027, 256: .013, 1024: .011}; sd_ = lambda ns: [SD[n] for n in ns]      # mean s.d. between draws measured for IndicBERT v2 (128: interpolated)
run("TF-IDF-like curve, local LLM, 9 budgets", .95, 2.6, .37, .57, BUDGETS, T1, sdf, 400)
run("TF-IDF-like curve, strong LLM, 9 budgets", .95, 2.6, .37, .80, BUDGETS, T1, sdf, 400)
for ns in ([16, 64, 256, 1024], [16, 32, 64, 256, 1024], [16, 32, 64, 128, 256, 1024]):
    for lab, pL in (("weak LLM", .45), ("local LLM", .57), ("stronger LLM", .70)): run(f"Encoder-like curve, {lab}, {len(ns)} budgets", .84, 3.6, .72, pL, ns, [3]*len(ns), sd_(ns), 400)
ns = [16, 32, 64, 256, 1024]
for m in (100, 400): run(f"Encoder-like curve, frontier LLM, {m} items", .84, 3.6, .72, .81, ns, [3]*5, sd_(ns), m)
for S in (1, 2, 5, 10): run(f"Encoder-like curve, local LLM, {S} draw{'s' if S > 1 else ''}", .84, 3.6, .72, .57, ns, [S]*5, sd_(ns), 400)
pd.DataFrame(R).to_csv(RESULTS/f"tables/simulation{'_plain' if PLAIN else ''}.csv", index=False)
