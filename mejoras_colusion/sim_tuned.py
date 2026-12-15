"""Experimentos E1-E5 sobre licitaciones SIMULADAS (ofertas crudas). No usa datos reales."""
import numpy as np, pandas as pd, sys, time
from scipy.stats import skew, kurtosis
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score

N, RATE, Q = 8000, 0.03, 0.03

def simular(seed, scenario, intensity):
    rng = np.random.default_rng(seed)
    M = 40
    sig = rng.uniform(0.05, 0.30, M)          # dispersion de costos por mercado
    lam = rng.integers(2, 8, M)               # oferentes extra por mercado
    mk = rng.integers(0, M, N)
    nb = 3 + rng.poisson(lam[mk])
    nb = np.minimum(nb, 15)
    # historial de proveedores: pool por mercado, 8 firmas
    rows = []
    y = (rng.random(N) < RATE).astype(int)
    for i in range(N):
        s, n = sig[mk[i]], nb[i]
        V = 100 * rng.lognormal(0, 0.3)
        bids = V * np.exp(rng.normal(0, s, n))
        if y[i]:
            sc = scenario if scenario != "mixto" else rng.choice(["cover", "tacito"])
            k = intensity
            if sc == "cover":
                w = bids.min() * np.exp(rng.uniform(0, 0.02))
                gap = rng.uniform(0.03, 0.12) * k + 0.0
                cov = w * (1 + gap + gap * 0.0) * np.exp(rng.normal(0, s * (1 - 0.8 * k), n - 1))
                bids = np.append(w, np.maximum(cov, w * (1 + 0.005)))
            else:  # tacito: todas casi identicas
                base = np.median(bids)
                sd = s * (1 - 0.85 * k)
                bids = base * np.exp(rng.normal(0, sd, n))
        rows.append(np.sort(bids))
    return mk, nb, y, rows

def features(rows, mk):
    F = []
    for b in rows:
        b1, b2 = b[0], b[1]; L = b[1:]
        sd_L = L.std(ddof=1)
        F.append([(b2 - b1) / b1, sd_L / L.mean(), b.std(ddof=1) / b.mean(),
                  (b2 - b1) / sd_L if sd_L > 1e-9 else np.nan,
                  skew(b), kurtosis(b), len(b)])
    F = pd.DataFrame(F, columns=["spread", "cv_l", "cv_all", "rd", "sk", "ku", "n"])
    F["rd"] = F["rd"].fillna(F["rd"].max())
    F["mk"] = mk
    return F

def prep(F, cols, segmentar):
    X = pd.DataFrame({"log_spread": np.log(F.spread + 1e-3), "cv_l": F.cv_l.clip(0, 2), "cv_all": F.cv_all.clip(0, 2),
                      "rd": np.log1p(F.rd.clip(0, 50)), "skew": F.sk, "kurt": F.ku.clip(-5, 20), "log_n": np.log(F.n)})[cols]
    if segmentar:
        keep = X[["log_n"]] if "log_n" in X else None
        Z = X.drop(columns=["log_n"], errors="ignore")
        g = Z.groupby(F.mk)
        med = g.transform("median"); iqr = g.transform(lambda s: s.quantile(.75) - s.quantile(.25))
        Z = (Z - med) / (iqr / 1.349).replace(0, 1)
        X = Z if keep is None else pd.concat([Z, keep], axis=1)
    return StandardScaler().fit_transform(X[cols].to_numpy())

def rankavg(a, b):
    r = lambda x: pd.Series(x).rank(pct=True).to_numpy()
    return (r(a) + r(b)) / 2

def evalua(y, s, q=Q):
    k = int(len(s) * q); top = np.argsort(-s)[:k]
    return dict(roc=roc_auc_score(y, s), pr=average_precision_score(y, s),
                prec=y[top].mean(), rec=y[top].sum() / y.sum())

EXP = {
 "E1 spread+CVperd":              (["log_spread", "cv_l"], False),
 "E1s E1 segmentado":             (["log_spread", "cv_l"], True),
 "E2 +CVall+RD":                  (["log_spread", "cv_l", "cv_all", "rd"], True),
 "E3 +log_n (E2+n)":              (["log_spread", "cv_l", "cv_all", "rd", "log_n"], True),
 "E3b +asim+curtosis":            (["log_spread", "cv_l", "cv_all", "rd", "skew", "kurt", "log_n"], True),
}

def main():
    out = []
    for scen in ["cover", "tacito", "mixto"]:
        for inten in [0.4, 0.7, 1.0]:
            for seed in range(3):
                t = time.time()
                mk, nb, y, rows = simular(seed, scen, inten)
                F = features(rows, mk)
                for name, (cols, seg) in EXP.items():
                    X = prep(F, cols, seg)
                    s_svm = -OneClassSVM(nu=0.03, gamma=0.1/(X.shape[1]*X.var())).fit(X).decision_function(X)
                    s_if = -IsolationForest(n_estimators=200, max_samples=256, random_state=seed, n_jobs=-1).fit(X).decision_function(X)
                    k = int(N * Q)
                    top = lambda s: set(np.argsort(-s)[:k])
                    inter = np.zeros(N); idx = list(top(s_svm) & top(s_if)); inter[idx] = 1
                    uni = np.zeros(N); uni[list(top(s_svm) | top(s_if))] = 1
                    for mname, sc in [("OCSVM", s_svm), ("IF", s_if), ("RankAvg", rankavg(s_svm, s_if))]:
                        out.append(dict(scen=scen, inten=inten, seed=seed, exp=name, modelo=mname, **evalua(y, sc)))
                    ia = y[idx].mean() if idx else 0
                    out.append(dict(scen=scen, inten=inten, seed=seed, exp=name, modelo="Interseccion (alerta fuerte)",
                                    roc=np.nan, pr=np.nan, prec=ia, rec=y[idx].sum() / y.sum()))
                    ul = list(top(s_svm) | top(s_if))
                    out.append(dict(scen=scen, inten=inten, seed=seed, exp=name, modelo="Union",
                                    roc=np.nan, pr=np.nan, prec=y[ul].mean(), rec=y[ul].sum() / y.sum()))
                # reglas simples (baseline extra)
                Xr = pd.DataFrame({"rd": F.rd, "cvl": -F.cv_l, "sp": F.spread})
                for rn, sc in [("Regla RD alto", F.rd.to_numpy()), ("Regla CV perd. bajo", -F.cv_l.to_numpy()),
                               ("Regla |RD| y CV bajo", (pd.Series(F.rd).rank(pct=True) + pd.Series(-F.cv_l).rank(pct=True)).to_numpy())]:
                    out.append(dict(scen=scen, inten=inten, seed=seed, exp="Baseline regla", modelo=rn, **evalua(y, sc)))
                print(scen, inten, seed, f"{time.time()-t:.0f}s", flush=True)
    pd.DataFrame(out).to_csv(sys.argv[1], index=False)

main()
