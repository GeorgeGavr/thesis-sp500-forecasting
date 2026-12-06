"""
Έλεγχοι που ζήτησε ο επιβλέπων, πάνω στο πρωτόκολλο v2 του return_distribution_experiment.py
(ίδια folds, embargo 5 ημερών, validation μόνο για επιλογή εποχών, επανεκπαίδευση σε train+val,
5 σπόροι, σ από log Σr², αξιολόγηση με Student-t).

1. ΣΤΑΣΙΜΟΠΟΙΗΣΗ με διαφορές αντί για log returns        --series logret | diff1 | diff2
       logret  r_t = log(P_t / P_{t-1})                    (όπως στην εργασία)
       diff1   r_t = P_t - P_{t-1}                         (πρώτη διαφορά τιμής)
       diff2   r_t = (P_t - P_{t-1}) - (P_{t-1} - P_{t-2}) (δεύτερη διαφορά τιμής)
   Η r_t αντικαθιστά τα log returns παντού όπου προκύπτουν από αυτά: log RV, vol_pct, vol_of_vol,
   volatility_5/10/20, return_lag_*, return_streak. Οι δείκτες που βγαίνουν από τιμές (RSI, MACD,
   SMA, Bollinger, drawdown, όγκος) μένουν ως έχουν.
   Στόχος: στα logret και diff1 ο στόχος r5 είναι το άθροισμα των r_t των επόμενων 5 ημερών
   (log απόδοση, αντίστοιχα μεταβολή τιμής σε μονάδες δείκτη). Στο diff2 το άθροισμα δεύτερων
   διαφορών τηλεσκοπεί και δεν είναι κίνηση 5 ημερών, γι' αυτό οι στόχοι (r5 και log Σr²) μένουν
   ΙΔΙΟΙ με το diff1 (πρώτες διαφορές) και αλλάζουν μόνο οι είσοδοι.

2. ΤΡΕΙΣ ΕΚΔΟΧΕΣ ΤΟΥ μ (το σ μένει του κάθε μοντέλου)
       c    σταθερό: μέσος όρος r5 στο train+val του fold
       r    κυλιόμενο: 5 × μέσος όρος των τελευταίων --mu-window ημερήσιων r (γνωστό στο κλείσιμο της j)
       own  μ του ίδιου του μοντέλου (δίκτυο ή Ridge)  — μόνο για LSTM, BiLSTM, BiLSTM+Attn, Ridge+HARsigma
   Έτσι διαχωρίζεται τι οφείλεται στο σ και τι στο μ.

3. ΜΟΝΟΠΛΕΥΡΟΣ ΕΛΕΓΧΟΣ ΠΡΟΣΗΜΩΝ στον S&P 500
   α) Στο ΔNLL: σε πόσα από τα folds κερδίζει το μοντέλο (binomial, H1: περισσότερα από το μισό).
   β) Στην κατεύθυνση: ποσοστό σωστού προσήμου του μ έναντι του κανόνα «πάντα άνοδος»
        - binomial μονόπλευρο σε μη επικαλυπτόμενες εβδομάδες (κάθε 5η γραμμή), H0: p = ποσοστό ανόδων
        - sign test σε επίπεδο fold: σε πόσα folds το μοντέλο έχει καλύτερο ποσοστό από το «πάντα άνοδος».

Εκτέλεση (από τη ρίζα του repo):
    python src/models/diff_mu_experiment.py --data data/processed/sp500_processed_long.csv --series logret
    python src/models/diff_mu_experiment.py --data data/processed/sp500_processed_long.csv --series diff1
    python src/models/diff_mu_experiment.py --data data/processed/sp500_processed_long.csv --series diff2
    python src/models/diff_mu_experiment.py --quick      # γρήγορος έλεγχος
    python src/models/diff_mu_experiment.py --models Const,HARsigma,Ridge+HARsigma   # χωρίς δίκτυα (δεν θέλει PyTorch)

Το --series logret πρέπει να αναπαράγει το κύριο πείραμα της εργασίας (έλεγχος ορθότητας).

4. ΕΠΙΠΛΕΟΝ ΕΛΕΓΧΟΙ
   --models ...,GARCH       baseline GARCH(1,1) (variance targeting, Gaussian QML, μόνο scipy): πρόβλεψη 5 ημερών
                            σ² = Σ_{i=1..5} [v + (α+β)^(i-1) (h_{j+1} − v)]. Δεν επηρεάζεται από το --shuffle-labels.
   --shuffle-labels         ανακατεύει τους στόχους του train+val (όπως στο return_distribution_experiment.py)·
                            το HARsigma εκπαιδεύεται επίσης στους ανακατεμένους στόχους. Το test μένει αληθινό.
   --shuffle-seed N         σπόρος του ανακατέματος (στην εργασία: 0 και 1)
   --seq-len N              μήκος παραθύρου εισόδου (προεπιλογή 20)
   Πάντα: πίνακας ΔNLL ανά fold (_perfold.csv) και σύγκριση χωρίς τα folds κρίσεων (2008-09, 2020).
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.signal import lfilter
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import volatility_experiment as ve  # noqa: E402
import return_distribution_experiment as rde  # noqa: E402

warnings.filterwarnings("ignore")

HORIZON, SEQ_LEN, SEEDS, CLIP, NN_CFG = ve.HORIZON, ve.SEQ_LEN, ve.SEEDS, ve.CLIP, ve.NN_CFG
NN_KINDS = rde.NN_KINDS
OWN_MU = NN_KINDS + ("Ridge+HARsigma",)     # μοντέλα με δικό τους μ
BENCH = "HARsigma"


# --------------------------------------------------------------------------------------
# Στασιμοποίηση
# --------------------------------------------------------------------------------------
def _streak(r):
    direction = np.sign(r).fillna(0)
    return (direction.groupby((direction != direction.shift()).cumsum()).cumsum()).clip(-5, 5) / 5.0


def build_frame(df, series, mu_window):
    """Αντικαθιστά τα log returns με την επιλεγμένη στάσιμη σειρά και ξαναϋπολογίζει ό,τι προκύπτει από αυτά."""
    df = df.copy()
    d1 = df["Close"].diff()
    r_input = {"logret": df["log_return"], "diff1": d1, "diff2": d1.diff()}[series]
    r_target = df["log_return"] if series == "logret" else d1
    df["log_return"] = r_input          # το όνομα μένει: ο υπόλοιπος κώδικας διαβάζει αυτή τη στήλη
    if series != "logret":
        for w in (5, 10, 20):
            if f"volatility_{w}" in df:
                df[f"volatility_{w}"] = r_input.rolling(w).std()
        if "vol_of_vol" in df and "volatility_20" in df:
            df["vol_of_vol"] = df["volatility_20"].rolling(20).std()
        for lag in (1, 2, 3, 5):
            if f"return_lag_{lag}" in df:
                df[f"return_lag_{lag}"] = r_input.shift(lag)
        if "return_streak" in df:
            df["return_streak"] = _streak(r_input)
    df = ve.add_vol_features(df)        # log_rv_*, persist, vol_pct, vol_of_vol, drawdown, ... και y_vol από r_input
    fwd = (r_target ** 2).rolling(HORIZON).sum().shift(-HORIZON)
    df["y_vol"] = np.log(np.maximum(fwd, ve.FLOOR))                       # στόχος σ (log Σr²)
    df["y_ret"] = r_target.rolling(HORIZON).sum().shift(-HORIZON)         # στόχος r5
    df["mu_roll"] = HORIZON * r_target.rolling(mu_window).mean()          # κυλιόμενο μ, γνωστό στη γραμμή j
    return df, r_input, r_target


def stationarity_report(name, x):
    try:
        from statsmodels.tsa.stattools import adfuller, kpss
    except Exception:
        print(f"[i] statsmodels δεν βρέθηκε: παραλείπεται ο έλεγχος στασιμότητας ({name})")
        return
    x = pd.Series(x).replace([np.inf, -np.inf], np.nan).dropna()
    adf = adfuller(x, autolag="AIC")[1]
    kp = kpss(x, regression="c", nlags="auto")[1]
    print(f"  Στασιμότητα {name:8s}: ADF p = {adf:.4f} (στάσιμη αν < 0,05) | KPSS p = {kp:.4f} (στάσιμη αν > 0,05)")


# --------------------------------------------------------------------------------------
# Έλεγχοι προσήμων
# --------------------------------------------------------------------------------------
def direction_tests(y, mu, fold_idx, n_folds):
    """Μονόπλευροι έλεγχοι: το πρόσημο του μ είναι σωστό συχνότερα από το «πάντα άνοδος»;"""
    up = (y > 0)
    hit = (mu > 0) == up
    out = dict(hit_all=hit.mean(), always_up_all=up.mean())
    sub = np.arange(0, len(y), HORIZON)           # μη επικαλυπτόμενες εβδομάδες
    k, n, p0 = int(hit[sub].sum()), len(sub), float(up[sub].mean())
    out.update(n_weeks=n, hit_weeks=k / n, always_up_weeks=p0,
               binom_p=float(stats.binomtest(k, n, p0, alternative="greater").pvalue))
    wins, total = 0, 0
    for i in range(n_folds):
        m = fold_idx == i
        if m.sum() == 0:
            continue
        total += 1
        wins += int(hit[m].mean() > up[m].mean())
    out.update(folds_better_than_always_up=f"{wins}/{total}",
               fold_sign_p=float(stats.binomtest(wins, total, 0.5, alternative="greater").pvalue))
    return out


# --------------------------------------------------------------------------------------
# GARCH(1,1) baseline
# --------------------------------------------------------------------------------------
def _garch_h(e, omega, alpha, beta, h0):
    """h[t] = ω + α e[t-1]² + β h[t-1], με h[0] = h0. Επιστρέφει h[0..n] (n+1 τιμές: η τελευταία είναι η πρόβλεψη του επόμενου βήματος)."""
    n = len(e)
    x = np.empty(n + 1)
    x[0] = h0
    x[1:] = omega + alpha * e ** 2
    h = np.empty(n + 1)
    h[0] = h0
    h[1:], _ = lfilter([1.0], [1.0, -beta], x[1:], zi=[beta * h0])
    return h


def garch_sigma5(r, fit_end, pred_rows, horizon=HORIZON):
    """σ 5 ημερών από GARCH(1,1) με variance targeting. r: ημερήσια σειρά (NaN στην αρχή), fit_end: τελευταία γραμμή του fit.
    Η πρόβλεψη στη γραμμή j χρησιμοποιεί μόνο r[..j]. Η κλίμακα κανονικοποιείται (δεν αλλάζει το αποτέλεσμα, βελτιώνει τη βελτιστοποίηση)."""
    r = np.asarray(r, dtype=np.float64)
    first = int(np.argmax(np.isfinite(r)))
    x = r[first:fit_end + 1]
    m, scale = x.mean(), x.std()
    e_all = np.nan_to_num((r[first:] - m) / scale)          # τυποποιημένα κατάλοιπα όλης της σειράς
    e_fit = e_all[: fit_end + 1 - first]
    v = 1.0                                                  # διασπορά-στόχος (μετά την τυποποίηση)

    def nll(th):
        a, b = th
        if a < 0 or b < 0 or a + b >= 0.9999:
            return 1e10
        h = _garch_h(e_fit, v * (1 - a - b), a, b, v)[:-1]
        h = np.maximum(h, 1e-12)
        return 0.5 * np.sum(np.log(h) + e_fit ** 2 / h)

    best = None
    for start in ((0.08, 0.90), (0.15, 0.80), (0.05, 0.60)):
        res = minimize(nll, start, method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-7, maxiter=400))
        if best is None or res.fun < best.fun:
            best = res
    a, b = best.x
    if a < 0 or b < 0 or a + b >= 0.9999:
        a, b = 0.08, 0.90
    omega = v * (1 - a - b)
    h = _garch_h(e_all, omega, a, b, v)                      # h[t] = διασπορά της e[t] δεδομένου του t-1 · h[t+1] χρησιμοποιεί την e[t]
    phi = a + b
    rows = np.asarray(pred_rows) - first
    h1 = h[rows + 1]                                         # πρόβλεψη διασποράς για την επόμενη ημέρα στη γραμμή j
    s2 = sum(v + phi ** (i - 1) * (h1 - v) for i in range(1, horizon + 1))
    return np.sqrt(np.maximum(s2, 1e-12)) * scale


# --------------------------------------------------------------------------------------
def crisis_flags(dates_by_fold):
    """True για folds με test που καλύπτει τις κρίσεις 2008-09 ή 2020."""
    wins = [(pd.Timestamp("2008-09-15"), pd.Timestamp("2009-03-31")),
            (pd.Timestamp("2020-02-20"), pd.Timestamp("2020-04-30"))]
    out = []
    for d0, d1 in dates_by_fold:
        out.append(any(d0 <= b and d1 >= a for a, b in wins))
    return np.array(out)


def fold_stats(fd):
    """fd: ΔNLL ανά fold. Μέσος όρος, μονόπλευρο t-test και sign test."""
    n = len(fd)
    t_p = float(stats.ttest_1samp(fd, 0, alternative="less").pvalue) if n > 2 else np.nan
    wins = int((fd < 0).sum())
    return dict(n_folds=n, mean=float(fd.mean()), better=f"{wins}/{n}", t_p=t_p,
                sign_p=float(stats.binomtest(wins, n, 0.5, alternative="greater").pvalue) if n else np.nan)


# --------------------------------------------------------------------------------------
def main():
    global SEQ_LEN
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", default="logret", choices=["logret", "diff1", "diff2"])
    ap.add_argument("--mu-window", type=int, default=252, help="ημέρες για το κυλιόμενο μ")
    ap.add_argument("--data", default=os.path.join("data", "processed", "sp500_processed_long.csv"))
    ap.add_argument("--root", default=None, help="ρίζα του repo (προεπιλογή: δύο φάκελοι πάνω από το script)")
    ap.add_argument("--features", default="regime", choices=["regime", "base"])
    ap.add_argument("--folds", type=int, default=ve.N_FOLDS)
    ap.add_argument("--models", default="Const,HARsigma,GARCH,Ridge+HARsigma,LSTM,BiLSTM,BiLSTM+Attn")
    ap.add_argument("--dist", default="t", choices=["t", "gauss"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--shuffle-labels", action="store_true", help="έλεγχος: ανακατεμένοι στόχοι στο train+val")
    ap.add_argument("--shuffle-seed", type=int, default=0)
    ap.add_argument("--seq-len", type=int, default=ve.SEQ_LEN, help="μήκος παραθύρου εισόδου (ημέρες)")
    args = ap.parse_args()
    if args.seq_len != ve.SEQ_LEN:
        ve.SEQ_LEN = rde.SEQ_LEN = SEQ_LEN = args.seq_len

    root = args.root or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    seeds = SEEDS[:1] if args.quick else SEEDS
    cfg = dict(NN_CFG, max_epochs=5, patience=3) if args.quick else dict(NN_CFG)
    cfg["sigma_target"] = "rv"
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if not ve.TORCH:
        dropped = [m for m in models if m in NN_KINDS]
        if dropped:
            print(f"[!] Δεν βρέθηκε PyTorch: παραλείπονται τα {dropped}")
        models = [m for m in models if m not in dropped]
    for need in ("Const", BENCH):
        if need not in models:
            models.insert(0, need)

    path = args.data if os.path.isabs(args.data) else os.path.join(root, args.data)
    raw = pd.read_csv(path, parse_dates=["Date"])
    base_cols = [c for c in raw.columns if c not in ("Date", "Close", "log_return", "target", "Volume")]
    df, r_input, r_target = build_frame(raw, args.series, args.mu_window)
    feats = base_cols + ve.REGIME_COLS if args.features == "regime" else base_cols

    tag = (f"diffmu_{args.series}_{args.features}_f{args.folds}" + ("_t" if args.dist == "t" else "")
           + (f"_w{args.seq_len}" if args.seq_len != 20 else "")
           + (f"_shuffled{args.shuffle_seed}" if args.shuffle_labels else ""))
    first_ok = int(df[ve.REGIME_COLS + ["persist"]].dropna().index[0])
    first_valid = first_ok + SEQ_LEN - 1
    F_raw = df[feats].replace([np.inf, -np.inf], np.nan).ffill().bfill().values.astype(np.float64)
    ret_all = df["y_ret"].values.astype(np.float64)
    vol_all = df["y_vol"].values.astype(np.float64)
    har_all = df[ve.HAR_COLS].values.astype(np.float64)
    mu_roll_all = df["mu_roll"].values.astype(np.float64)
    folds = ve.build_folds(len(df), first_valid, args.folds)
    n_folds = len(folds)
    device = ve.get_device() if ve.TORCH else None

    print("=" * 80)
    print(f"ΣΕΙΡΑ: {args.series} | features={args.features} ({len(feats)}) | folds={n_folds} | "
          f"σ-στόχος: log Σr² | κατανομή: {args.dist} | μ κυλιόμενο: {args.mu_window} ημέρες | "
          f"παράθυρο={SEQ_LEN} | device={device}" + (f" | SHUFFLE (σπόρος {args.shuffle_seed})" if args.shuffle_labels else ""))
    stationarity_report("εισόδου", r_input)
    if args.series == "diff2":
        stationarity_report("στόχου", r_target)
    print("=" * 80)

    r_np = r_target.values.astype(np.float64)
    dates = df["Date"].values
    fold_dates = [(pd.Timestamp(dates[f["test"][0]]), pd.Timestamp(dates[f["test"][-1]])) for f in folds]
    shuf_rng = np.random.default_rng(args.shuffle_seed)
    Y, NU = [], []
    SIG = {m: [] for m in models}
    OWN = {m: [] for m in models if m in OWN_MU}
    MUC, MUR = [], []
    history = []

    for k, f in enumerate(folds, 1):
        fit_rows = np.concatenate([f["train"], f["val"]])
        yr, yv = ret_all.copy(), vol_all.copy()
        if args.shuffle_labels:      # ίδια μετάθεση σε r5 και log RV (όπως στο return_distribution_experiment.py)
            perm = shuf_rng.permutation(len(fit_rows))
            yr[fit_rows] = yr[fit_rows][perm]
            yv[fit_rows] = yv[fit_rows][perm]
        yte = ret_all[f["test"]]
        mu1, sd1 = yr[f["train"]].mean(), yr[f["train"]].std()
        mu2, sd2 = yr[fit_rows].mean(), yr[fit_rows].std()
        mv1, sv1 = yv[f["train"]].mean(), yv[f["train"]].std()
        mv2, sv2 = yv[fit_rows].mean(), yv[fit_rows].std()
        Y.append(yte)
        MUC.append(np.full(len(yte), mu2))
        MUR.append(mu_roll_all[f["test"]])

        sc1 = StandardScaler().fit(F_raw[f["train"]])
        F1 = np.clip(sc1.transform(F_raw), -CLIP, CLIP).astype(np.float32)
        T1 = np.stack([(yr - mu1) / sd1, (yv - mv1) / sv1], axis=1).astype(np.float32)
        Xtr, ytr_s = ve.make_windows(F1, T1, f["train"])
        Xva, yva_s = ve.make_windows(F1, T1, f["val"])
        sc2 = StandardScaler().fit(F_raw[fit_rows])
        F2 = np.clip(sc2.transform(F_raw), -CLIP, CLIP).astype(np.float32)
        T2 = np.stack([(yr - mu2) / sd2, (yv - mv2) / sv2], axis=1).astype(np.float32)
        Xfit, yfit_s = ve.make_windows(F2, T2, fit_rows)
        Xte, _ = ve.make_windows(F2, np.zeros(len(ret_all), dtype=np.float32), f["test"])

        def har_sigma(train_rows, pred_rows):
            lr = LinearRegression().fit(har_all[train_rows], yv[train_rows])
            res = yv[train_rows] - lr.predict(har_all[train_rows])
            return np.sqrt(np.exp(lr.predict(har_all[pred_rows]) + 0.5 * res.var()))

        nu_k = rde.fit_nu((yr[fit_rows] - mu2) / har_sigma(fit_rows, fit_rows)) if args.dist == "t" else None
        NU.append(np.full(len(yte), np.nan if nu_k is None else nu_k))

        for m in models:
            t0 = time.time(); own = None; info = ""
            if m == "Const":
                st = np.full(len(yte), sd2)
            elif m == "HARsigma":
                st = har_sigma(fit_rows, f["test"])
            elif m == "GARCH":
                st = garch_sigma5(r_np, int(fit_rows[-1]), f["test"])
            elif m == "Ridge+HARsigma":
                own = Ridge(alpha=rde.RIDGE_ALPHA_RET).fit(Xfit[:, -1, :], yr[fit_rows]).predict(Xte[:, -1, :])
                st = har_sigma(fit_rows, f["test"])
            else:
                pv, pt, epochs = [], [], []
                for s in seeds:
                    model, ep = rde.train_dist(m, Xtr, ytr_s, Xva, yva_s, s, device, cfg, history, dict(fold=k))
                    pv.append(rde.predict2(model, Xva, device))
                    final = rde.train_dist_fixed(m, Xfit, yfit_s, ep, s, device, cfg)
                    pt.append(rde.predict2(final, Xte, device))
                    epochs.append(ep)
                own = np.mean([a for a, _ in pt], axis=0) * sd2 + mu2
                lrv_v = np.mean([b for _, b in pv], axis=0) * sv1 + mv1
                lrv_t = np.mean([b for _, b in pt], axis=0) * sv2 + mv2
                s2v = np.var(yv[f["val"]] - lrv_v)                     # Jensen: διασπορά υπολοίπων από το validation
                st = np.sqrt(np.exp(lrv_t + 0.5 * s2v))
                info = f"| εποχές {epochs}"
            SIG[m].append(st)
            if m in OWN:
                OWN[m].append(own)
            n_c = rde.score_nll(yte, np.full(len(yte), mu2), st, nu_k).mean()
            n_o = f" | NLL(μ μοντέλου) {rde.score_nll(yte, own, st, nu_k).mean():7.3f}" if own is not None else ""
            print(f"Fold {k:2d} | {m:15s} | NLL(μ σταθερό) {n_c:7.3f}{n_o} | {time.time() - t0:5.1f}s {info}")

    # ---------------- Συγκεντρωτικά ----------------
    y = np.concatenate(Y)
    fold_idx = np.concatenate([np.full(len(a), i) for i, a in enumerate(Y)])
    mu_c, mu_r = np.concatenate(MUC), np.concatenate(MUR)
    sig = {m: np.concatenate(SIG[m]) for m in models}
    own = {m: np.concatenate(OWN[m]) for m in OWN}
    nu_all = np.concatenate(NU) if args.dist == "t" else None
    rng = np.random.default_rng(0)

    nll = {}
    for m in models:
        nll[(m, "c")] = rde.score_nll(y, mu_c, sig[m], nu_all)
        nll[(m, "r")] = rde.score_nll(y, mu_r, sig[m], nu_all)
        if m in own:
            nll[(m, "own")] = rde.score_nll(y, own[m], sig[m], nu_all)

    rows = []
    for m in models:
        for v, label in (("c", "σταθερό μ"), ("r", "κυλιόμενο μ"), ("own", "μ μοντέλου")):
            if (m, v) in nll:
                rows.append(dict(model=m, mu=label, NLL=nll[(m, v)].mean(),
                                 CRPS=rde.gauss_crps(y, {"c": mu_c, "r": mu_r, "own": own.get(m)}[v], sig[m]).mean()))
    T1 = pd.DataFrame(rows).round(4)

    comps = []

    def add(name, a, b, who):
        c = rde.compare(nll[a] - nll[b], fold_idx, n_folds, rng)
        comps.append(dict(σύγκριση=name, μοντέλο=who, ΔNLL=c["mean"], lo=c["lo"], hi=c["hi"],
                          folds_καλύτερο=c["better"], fold_t_p=c["t_p"], fold_sign_p=c["sign_p"],
                          κρίση=rde.verdict(c, "αναφορά")))

    for m in models:
        if m in ("Const", BENCH, "GARCH"):
            continue
        if m in NN_KINDS:       # το Ridge+HARsigma έχει το ίδιο σ με το HAR: η σύγκριση σ δεν έχει νόημα
            add("(1) σ μόνο, μ σταθερό: μοντέλο έναντι HARsigma", (m, "c"), (BENCH, "c"), m)
            add("(2) σ μόνο, μ κυλιόμενο: μοντέλο έναντι HARsigma", (m, "r"), (BENCH, "r"), m)
        if (m, "own") in nll:
            add("(3) όπως στην εργασία: μ μοντέλου έναντι HARsigma με σταθερό μ", (m, "own"), (BENCH, "c"), m)
            add("(4) τι προσθέτει το μ του μοντέλου (έναντι σταθερού μ)", (m, "own"), (m, "c"), m)
    add("(5) κυλιόμενο έναντι σταθερού μ, με σ του HAR", (BENCH, "r"), (BENCH, "c"), BENCH)
    if "GARCH" in models:
        add("(6) σ μόνο, μ σταθερό: GARCH έναντι HARsigma", ("GARCH", "c"), (BENCH, "c"), "GARCH")
        for m in models:
            if m in NN_KINDS:
                add("(7) σ μόνο, μ σταθερό: μοντέλο έναντι GARCH", (m, "c"), ("GARCH", "c"), m)
    T2 = pd.DataFrame(comps).round(4)

    up = (y > 0)
    cand = {"Κυλιόμενο μ": mu_r}
    cand.update({f"{m} (μ μοντέλου)": own[m] for m in own})
    drows = []
    for name, mu in cand.items():
        d = direction_tests(y, mu, fold_idx, n_folds)
        drows.append(dict(πρόβλεψη_προσήμου=name, **d))
    T3 = pd.DataFrame(drows).round(4)

    # ---- ΔNLL ανά fold (σ μόνο, σταθερό μ) και χωρίς τα folds κρίσεων ----
    crisis = crisis_flags(fold_dates)
    pf = pd.DataFrame(dict(fold=np.arange(1, n_folds + 1),
                           test_από=[a.date() for a, _ in fold_dates], test_έως=[b.date() for _, b in fold_dates],
                           κρίση=crisis))
    cmp_models = [m for m in models if m in NN_KINDS or m == "GARCH"]   # Ridge+HARsigma έχει το ίδιο σ με το HAR
    fold_d = {}
    for m in cmp_models:
        d = nll[(m, "c")] - nll[(BENCH, "c")]
        fd = np.array([d[fold_idx == i].mean() for i in range(n_folds)])
        fold_d[m] = fd
        pf[f"ΔNLL_{m}_vs_HAR"] = fd
    pf = pf.round(4)
    rob = []
    for m in cmp_models:
        for label, mask in (("όλα τα folds", np.ones(n_folds, bool)), ("χωρίς folds κρίσεων", ~crisis)):
            if mask.sum() > 2:
                rob.append(dict(μοντέλο=m, folds=label, **fold_stats(fold_d[m][mask])))
    T4 = pd.DataFrame(rob).round(4)

    out = os.path.join(root, "results", "tables")
    os.makedirs(out, exist_ok=True)
    T1.to_csv(os.path.join(out, f"{tag}_nll.csv"), index=False)
    T2.to_csv(os.path.join(out, f"{tag}_comparisons.csv"), index=False)
    T3.to_csv(os.path.join(out, f"{tag}_direction.csv"), index=False)
    pf.to_csv(os.path.join(out, f"{tag}_perfold.csv"), index=False)
    T4.to_csv(os.path.join(out, f"{tag}_crisis_robustness.csv"), index=False)
    if history:
        pd.DataFrame(history).round(4).to_csv(os.path.join(out, f"{tag}_history.csv"), index=False)
    np.savez(os.path.join(root, "results", f"{tag}_predictions.npz"), y=y, fold=fold_idx, mu_const=mu_c, mu_roll=mu_r,
             **{f"{m.replace('+', '_')}_sig": sig[m] for m in models},
             **{f"{m.replace('+', '_')}_mu_own": own[m] for m in own})

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print("\n" + "=" * 80)
    print("1. NLL ανά μοντέλο και εκδοχή μ (χαμηλότερο = καλύτερο)")
    print(T1.to_string(index=False))
    print("\n2. Συγκρίσεις ΔNLL (αρνητικό = καλύτερο το μοντέλο). Τα p είναι μονόπλευρα.")
    print(T2.to_string(index=False))
    print(f"\n3. Έλεγχος προσήμων (μονόπλευρος). Ποσοστό «πάντα άνοδος» σε όλες τις γραμμές: {up.mean():.4f}")
    print(T3.to_string(index=False))
    print("\n4. ΔNLL ανά fold έναντι HARsigma (σ μόνο, σταθερό μ· αρνητικό = καλύτερο το μοντέλο). κρίση=True: το test καλύπτει 2008-09 ή 2020")
    print(pf.to_string(index=False))
    print("\n5. Ισχυρότητα: όλα τα folds έναντι χωρίς τα folds κρίσεων (σ μόνο, σταθερό μ)")
    print(T4.to_string(index=False))
    if args.shuffle_labels:
        print("\n[!] SHUFFLE: οι τιμές (1)/(2) πρέπει να ΜΗΝ δείχνουν καλύτερο από το HARsigma· το GARCH δεν επηρεάζεται από το ανακάτεμα.")
    print(f"\nΑρχεία: {out}")
    if args.series != "logret":
        print("\n[i] Στα diff1/diff2 ο στόχος είναι μεταβολή τιμής σε μονάδες δείκτη και όχι ποσοστιαία απόδοση: "
              "το NLL ΔΕΝ συγκρίνεται άμεσα με το logret. Συγκρίνονται μόνο οι διαφορές ΔNLL ανάμεσα σε μοντέλα της ίδιας σειράς.")


if __name__ == "__main__":
    main()
