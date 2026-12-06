"""McNemar, paired bootstrap, Holm and correlation tests on saved predictions.

Usage: python scripts/statistical_tests.py   (writes results/statistical_tests.json)
"""
import sys, json, math, zipfile, re, html
from pathlib import Path
import numpy as np
from scipy.stats import binomtest, pearsonr, spearmanr, norm, t as tdist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import metrics, config

D = np.load(ROOT / "results" / "per_sample_predictions.npz")
y = D["y"]; N = len(y)
names = [k for k in D.files if k != "y"]
P = {k: D[k] for k in names}
rng = np.random.default_rng(20260501)
B = 10000
IDX = rng.integers(0, N, size=(B, N))
Z = 1.959963984
DISTRESS = np.array([config.LABEL_TO_IDX[e] for e in metrics.DISTRESS])

def wilson(k, n):
    p = k / n; d = 1 + Z**2 / n
    c = (p + Z**2 / (2*n)) / d
    h = Z * math.sqrt(p*(1-p)/n + Z**2/(4*n*n)) / d
    return c - h, c + h

def mcnemar(pa, pb):
    ca, cb = pa == y, pb == y
    b = int(np.sum(ca & ~cb)); c = int(np.sum(~ca & cb))
    p = 1.0 if b + c == 0 else binomtest(min(b, c), b + c, 0.5).pvalue
    return b, c, min(1.0, p)

def per_sample_css(p):
    return 1.0 - metrics._COST_MATRIX[y, p] / metrics.MAX_COST

def dr_arrays(p):
    td = np.isin(y, DISTRESS); pd_ = np.isin(p, DISTRESS)
    return td, td & pd_

def boot_diff(stat_fn, pa, pb):
    """paired percentile bootstrap of stat(a)-stat(b)."""
    d = stat_fn(pa)[IDX].mean(1) - stat_fn(pb)[IDX].mean(1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))

def acc_vec(p): return (p == y).astype(float)
def css_vec(p): return per_sample_css(p)
def dr_stat_boot(p):  # returns per-sample indicator array for distress recall bootstrap
    td, hit = dr_arrays(p)
    return td, hit

def boot_dr(pa, pb):
    tda, ha = dr_arrays(pa); tdb, hb = dr_arrays(pb)
    num = ha[IDX].sum(1) / tda[IDX].sum(1) - hb[IDX].sum(1) / tdb[IDX].sum(1)
    return float(np.percentile(num, 2.5)), float(np.percentile(num, 97.5))

def holm(pvals):
    order = np.argsort(pvals); m = len(pvals); out = np.zeros(m); running = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (m - rank) * pvals[i]); running = max(running, adj); out[i] = running
    return out

R = {"N_test": int(N), "bootstrap_resamples": B, "seed": 20260501}

# 1. Accuracy with Wilson 95% CI
R["accuracy_ci"] = {}
for k in names:
    c = int((P[k] == y).sum()); lo, hi = wilson(c, N)
    R["accuracy_ci"][k] = {"correct": c, "acc": round(c / N * 100, 2), "wilson95": [round(lo*100, 2), round(hi*100, 2)]}

# 2. Proposed vs each comparator: McNemar + Holm + paired bootstrap of accuracy, CSS, DR
comps = [k for k in names if k != "Proposed"]
rows = []
for k in comps:
    b, c, p = mcnemar(P["Proposed"], P[k])
    d_acc = float(((P["Proposed"] == y).mean() - (P[k] == y).mean()) * 100)
    lo, hi = boot_diff(acc_vec, P["Proposed"], P[k]); lo, hi = lo*100, hi*100
    rows.append(dict(comparator=k, delta_acc_pp=round(d_acc, 2), ci95=[round(lo, 2), round(hi, 2)],
                     discordant_prop_only=b, discordant_comp_only=c, mcnemar_p=p))
adj = holm(np.array([r["mcnemar_p"] for r in rows]))
for r, a in zip(rows, adj):
    r["holm_p"] = float(min(1.0, a))
R["proposed_vs_each"] = rows

# CSS and DR differences vs key baselines
R["css_dr_differences"] = {}
for k in ["SumRule", "ProductRule", "CNN1", "CNN2", "CNN3", "no_residual_se", "no_learned_fusion", "no_se", "no_branch48", "no_branch96", "no_branch192"]:
    dc = float((per_sample_css(P["Proposed"]).mean() - per_sample_css(P[k]).mean()))
    lo, hi = boot_diff(css_vec, P["Proposed"], P[k])
    tda, _ = dr_arrays(P["Proposed"])
    dd = float(np.mean(dr_arrays(P["Proposed"])[1][tda]) - np.mean(dr_arrays(P[k])[1][dr_arrays(P[k])[0]]))
    dlo, dhi = boot_dr(P["Proposed"], P[k])
    R["css_dr_differences"][k] = {"delta_css": round(dc, 4), "css_ci95": [round(lo, 4), round(hi, 4)],
                                   "delta_dr_pp": round(dd*100, 2), "dr_ci95_pp": [round(dlo*100, 2), round(dhi*100, 2)]}

# 3. One-sample exact binomial tests against published 82.63% (single-split comparison; the published value is itself an average over 10 splits)
pub = 0.8263
kb = int((P["Proposed"] == y).sum())
R["vs_published"] = {
    "published": pub,
    "proposed_best_epoch_correct": kb,
    "binomial_two_sided_p": float(binomtest(kb, N, pub).pvalue),
}
kf = round(0.8342857 * N)
R["vs_published"]["final_epoch_correct_approx"] = int(kf)
R["vs_published"]["final_epoch_binomial_two_sided_p"] = float(binomtest(kf, N, pub).pvalue)

# 4. Correlation between accuracy and CSS across logged models (from Metric_Validation sheet)
def read_sheet(xlsx, sheet_name):
    z = zipfile.ZipFile(xlsx)
    ss = []
    if "xl/sharedStrings.xml" in z.namelist():
        x = z.read("xl/sharedStrings.xml").decode()
        for si in re.findall(r"<si>(.*?)</si>", x, re.S):
            ss.append(html.unescape("".join(re.findall(r"<t[^>]*>(.*?)</t>", si, re.S))))
    wb = z.read("xl/workbook.xml").decode()
    names_ = re.findall(r'<sheet [^>]*name="([^"]+)"', wb)
    idx = names_.index(sheet_name)
    x = z.read(f"xl/worksheets/sheet{idx+1}.xml").decode()
    grid = []
    for row in re.findall(r"<row[^>]*>(.*?)</row>", x, re.S):
        vals = {}
        for attrs, body in re.findall(r"<c ([^>]*?)(?:/>|>(.*?)</c>)", row, re.S):
            ref = re.search(r'r="([A-Z]+)\d+"', attrs).group(1)
            t_ = re.search(r't="(\w+)"', attrs)
            v = re.search(r"<v>(.*?)</v>", body or "")
            isx = re.search(r"<t[^>]*>(.*?)</t>", body or "", re.S)
            if t_ and t_.group(1) == "s" and v: vals[ref] = ss[int(v.group(1))]
            elif isx: vals[ref] = html.unescape(isx.group(1))
            elif v: vals[ref] = v.group(1)
        grid.append(vals)
    return grid

grid = read_sheet(ROOT / "results/kdef_results.xlsx", "Metric_Validation")
recs = []
for r in grid[1:]:
    try:
        recs.append((r["A"], float(r["C"]), float(r["E"]), r["B"]))
    except (KeyError, ValueError):
        pass
nonprop = [(a, c, e) for a, c, e, cat in recs if cat != "this_work"]
allm = [(a, c, e) for a, c, e, cat in recs]
def corr_block(rows_):
    acc = np.array([r[1] for r in rows_]); css = np.array([r[2] for r in rows_])
    r_, p_ = pearsonr(acc, css); rho, prho = spearmanr(acc, css)
    m = len(acc); bs = []
    rng2 = np.random.default_rng(7)
    for _ in range(B):
        ii = rng2.integers(0, m, m)
        if np.std(acc[ii]) > 0 and np.std(css[ii]) > 0:
            bs.append(np.corrcoef(acc[ii], css[ii])[0, 1])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(n=m, pearson_r=round(r_, 3), pearson_p=float(p_), spearman_rho=round(rho, 3), spearman_p=float(prho),
                bootstrap_r_ci95=[round(float(lo), 3), round(float(hi), 3)])
R["correlation_accuracy_css"] = {"non_proposed_24": corr_block(nonprop), "all_25_incl_proposed": corr_block(allm)}

# 5. Screening (10-epoch) comparisons using logged accuracies; two-proportion z-tests vs ablate_full
exp = json.load(open(ROOT / "results/experiments_log.json"))
base = exp["ablate_full"]
bn, bp = base["test_size"], base["accuracy"]
scr_rows = []
for k, v in exp.items():
    if k == "ablate_full": continue
    n2, p2 = v["test_size"], v["accuracy"]
    pooled = (bp * bn + p2 * n2) / (bn + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1/bn + 1/n2))
    z = (p2 - bp) / se; p = 2 * norm.sf(abs(z))
    scr_rows.append(dict(experiment=k, category=v["category"], acc_pct=round(p2*100, 2), delta_pp=round((p2-bp)*100, 2), n_test=n2, z=round(z, 2), p=p))
adj_s = holm(np.array([r["p"] for r in scr_rows]))
for r, a in zip(scr_rows, adj_s):
    r["holm_p"] = float(min(1.0, a)); r["p"] = float(r["p"])
R["screening_vs_baseline"] = scr_rows
R["screening_note"] = "Two-proportion z-tests against ablate_full (34.0%). Screening runs share the full test set, so this test is approximate (unpaired); pose runs use different test sets."

json.dump(R, open(ROOT / "results/statistical_tests.json", "w"), indent=2)
print("saved", ROOT / "results/statistical_tests.json")
print(json.dumps({k: R[k] for k in ["accuracy_ci"]}, indent=1)[:1500])
print("\nPROPOSED vs EACH")
for r in rows: print(f"{r['comparator']:18s} d={r['delta_acc_pp']:+6.2f}pp CI={r['ci95']} b={r['discordant_prop_only']} c={r['discordant_comp_only']} p={r['mcnemar_p']:.3g} holm={r['holm_p']:.3g}")
print("\nCSS/DR")
for k, v in R["css_dr_differences"].items(): print(k, v)
print("\nPUBLISHED", R["vs_published"])
print("\nCORR", json.dumps(R["correlation_accuracy_css"], indent=1))
print("\nSCREEN")
for r in scr_rows: print(f"{r['experiment']:22s} {r['acc_pct']:6.2f} d={r['delta_pp']:+6.2f} n={r['n_test']} p={r['p']:.3g} holm={r['holm_p']:.3g}")
