"""9조 텐션암 — 모델 10+2: RF 배깅 (32개 중 10개 선택 + H8 · H13 고정), 8.3k 규칙 없음

최종모델.py(RF 배깅 + 8.3k)를 그대로 복사하고 바꾼 곳만:
  - 8.3k 규칙 없음 (임계값 = 배깅 확률의 안쪽 OOF, 판정 = p >= thr)
  - 뽑기마다 기존 후보 32개에서 10개 선택(AUC → |r| > 0.85 → VIF > 10) + 아래 2개는 항상 추가 → 12개로 RF
      H8_ring_2-4k   : 충격마다 직후 8 ms(200점) 주 울림 주파수(1–12 kHz 최대)가 2–4 kHz 인 비율,
                       (k + M·p0) / (n + M), p0 = '학습 쪽 정상'의 합동 비율 (fold 안에서 계산 → 정직), M = 5
      H13_share_2-4k : Welch PSD 로 2–4 kHz / 1–11 kHz 에너지 비율, log10
  - H3_kurt_1-2k(1–2 kHz 첨도)도 계산은 하지만 모델에는 안 씀 (비교 실험 cfg="new" 용)

구성 이름 (cfg): p2 = 이 모델 · base = 32개 중 10개 (규칙 없음) · new = 35개(+H8 · H13 · H3) 중 10개

사용
  python 모델_10p2.py 예측 <train 폴더> <새 폴더> <출력 csv> [cfg=p2]   # 제출 파일 (file,label) + _상세.csv
  python 모델_10p2.py <train 폴더> <출력 폴더> [reps=20] [cfg=p2]       # 같은 분할 중첩 교차검증 → summary.json
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg, signal, stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import fbeta_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
FS, TR, P = 25000, 500, 40
HP_HZ, BAND = 10, (2500, 5000)
K_FEATURES, R_MAX, VIF_MAX, THR_TOL = 10, 0.85, 10, 0.02
N_BAGS, BAG_FRAC = 10, 0.8
H8_WIN, H8_M = 200, 5.0                         # 8 ms · 보정 강도(가상 충격 5개)
TS = np.round(np.arange(0.05, 0.951, 0.01), 2)
NEW = ["H8_ring_2-4k", "H13_share_2-4k", "H3_kurt_1-2k"]


def read_signal(path):
    try:
        return np.loadtxt(path, encoding="utf-8-sig")
    except ValueError:
        return np.loadtxt(path, encoding="utf-8-sig", skiprows=1)


def load_train(folder):
    X, y, names = [], [], []
    for sub, lab in (("normal", 0), ("abnormal", 1)):
        for p in sorted((Path(folder) / sub).glob("*.csv")):
            X.append(read_signal(p)); y.append(lab); names.append(p.stem)
    return np.stack(X), np.array(y), names


def _sos(lo, hi=None):
    return signal.butter(4, lo if hi is None else [lo, hi], "highpass" if hi is None else "bandpass", fs=FS, output="sos")


SOS = {"hp10": _sos(HP_HZ), "hp200": _sos(200)}
BANDS = {"b1_25": (1000, 2500), "b25_5": BAND, "b5_8": (5000, 8000), "b8_11": (8000, 11000), "b11_12": (11000, 12400)}
for _k, (_a, _b) in BANDS.items():
    SOS[_k] = _sos(_a, _b)
SOS_12 = _sos(1000, 2000)


def ar_whiten(x, p=P):
    r = np.correlate(x[:20000], x[:20000], "full")[19999:19999 + p + 1]
    a = linalg.solve_toeplitz(r[:p], r[1:p + 1])
    return signal.lfilter(np.r_[1, -a], [1], x)[p:]


def seg_kurt(x, L=2500):
    s = x[:len(x) // L * L].reshape(-1, L)
    return stats.kurtosis(s, axis=1, fisher=False).mean()


def basic(x, p):
    r = np.sqrt((x ** 2).mean())
    return {p + "rms": r, p + "kurt": stats.kurtosis(x, fisher=False), p + "crest": np.abs(x).max() / r, p + "segk": seg_kurt(x)}


def shape(x, p):
    d = basic(x, p)
    dx = np.diff(x)
    ddx = np.diff(dx)
    m = np.sqrt(dx.var() / x.var())
    d[p + "hj_mob"] = m
    d[p + "hj_cpx"] = np.sqrt(ddx.var() / dx.var()) / m
    f, Pw = signal.welch(x, FS, nperseg=4096)
    d[p + "centroid"] = (f * Pw).sum() / Pw.sum()
    for lo, hi in [(10, 1000), (1000, 2500), (2500, 5000), (5000, 8000), (8000, 12500)]:
        d[p + f"er_{lo // 1000}_{hi // 1000}k"] = Pw[(f >= lo) & (f < hi)].sum() / Pw.sum()
    return d


def features(name, raw):
    """최종모델.py features 그대로 + 새 피처 3개(H8 은 원재료 k · n 만)"""
    x = raw - raw.mean()
    d = {"file": name}
    v = {k: signal.sosfiltfilt(s, x)[TR:-TR] for k, s in SOS.items()}
    d.update(shape(v["hp10"], "A_"))
    d.update(shape(v["hp200"], "H2_"))
    for k in BANDS:
        d.update(basic(v[k], k + "_"))
    xh = signal.sosfiltfilt(SOS["hp10"], x)
    w = ar_whiten(xh)[TR:-TR]
    d.update({k: v_ for k, v_ in basic(w, "D_").items() if k != "D_rms"})
    sig = np.median(np.abs(w)) / 0.6745
    pk, pr = signal.find_peaks(np.abs(w), height=8 * sig, distance=250)
    amp = pr["peak_heights"] / sig
    d["D_nimp"] = len(pk)
    xs = xh[TR:-TR]
    env = np.abs(signal.hilbert(xs))
    d["I_density"] = (np.convolve(env > np.median(env) * 6, np.ones(250), "same") > 0).mean()
    for k in ["I_top5_ratio", "I_count_per_max", "I_interval_cv", "R_fpeak_med", "R_frac_2_5k", "R_ring_25_58", "R_ring_811_58"]:
        d[k] = np.nan
    if len(amp):
        s_ = np.sort(amp)[::-1]
        d["I_top5_ratio"] = s_[:5].mean() / s_[0]
        d["I_count_per_max"] = len(amp) / s_[0]
    if len(pk) >= 3:
        iv = np.diff(pk)
        d["I_interval_cv"] = iv.std() / iv.mean()
    fr = np.fft.rfftfreq(1024, 1 / FS)
    fp, r25, r811 = [], [], []
    for p0 in pk[np.argsort(amp)[::-1][:20]]:
        seg = xs[p0:p0 + 300]
        if len(seg) < 300:
            continue
        Sp = np.abs(np.fft.rfft(seg * np.hanning(300), 1024)) ** 2
        m = (fr >= 1000) & (fr < 12000)
        fp.append(fr[m][Sp[m].argmax()] / 1000)
        e = lambda a, b: Sp[(fr >= a) & (fr < b)].sum() + 1e-20  # noqa: E731
        r25.append(e(2000, 5000) / e(5000, 8000))
        r811.append(e(8000, 11000) / e(5000, 8000))
    if fp:
        d["R_fpeak_med"] = np.median(fp)
        d["R_frac_2_5k"] = np.mean((np.array(fp) >= 2) & (np.array(fp) < 5))
        d["R_ring_25_58"] = np.median(r25)
        d["R_ring_811_58"] = np.median(r811)
    f, t, Sx = signal.stft(xs, FS, nperseg=512, noverlap=384)
    A2 = np.abs(Sx) ** 2
    sk = (A2 ** 2).mean(1) / (A2.mean(1) ** 2 + 1e-30) - 2
    d["SK_200_3k"] = sk[(f >= 200) & (f < 3000)].mean()

    # ---- 새 피처 ----
    # H8 원재료: 모든 충격, 직후 8 ms. w[i] 는 xh[i + P + TR] 이므로 xs 에서는 i + P 가 충격 위치
    m = (fr >= 1000) & (fr < 12000)
    k24 = n_ok = 0
    for p0 in pk:
        seg = xs[p0 + P:p0 + P + H8_WIN]
        if len(seg) < H8_WIN:
            continue
        Sp = np.abs(np.fft.rfft(seg * np.hanning(H8_WIN), 1024)) ** 2
        fd = fr[m][Sp[m].argmax()]
        n_ok += 1
        k24 += 2000 <= fd < 4000
    d["_h8k"], d["_h8n"] = k24, n_ok
    fw, Pw = signal.welch(v["hp10"], FS, nperseg=4096)
    d["H13_share_2-4k"] = np.log10(Pw[(fw >= 2000) & (fw < 4000)].sum() / Pw[(fw >= 1000) & (fw < 11000)].sum())
    b12 = signal.sosfiltfilt(SOS_12, x)[TR:-TR]
    d["H3_kurt_1-2k"] = np.log10(stats.kurtosis(b12, fisher=False))

    r = np.correlate(xs, xs, "full")[len(xs) - 1:len(xs) + P + 1]
    return d, r / r[0]


RAW_NEW = ["H13_share_2-4k", "H3_kurt_1-2k", "_h8k", "_h8n"]


def build_X(df):
    """최종모델.py build_X 그대로 (새 피처 열은 로그 변환에서 제외하고 그대로 붙임)"""
    extra = df[RAW_NEW]
    df = df.drop(columns=RAW_NEW)
    X = pd.DataFrame(index=df.index)
    no_log = {"R_frac_2_5k", "SK_200_3k"}
    for c in df.columns:
        if c == "file":
            continue
        X[c] = df[c].values if c in no_log else np.log(df[c].astype(float).clip(lower=1e-6 if c.startswith(("I_", "R_")) else 1e-9)).values
    X["R_811_over_58"] = np.log(df.b8_11_rms / df.b5_8_rms).values
    X["R_811_over_25"] = np.log(df.b8_11_rms / df.b25_5_rms).values
    X["AR_resid"] = np.nan
    for c in RAW_NEW:
        X[c] = extra[c].astype(float).values
    return X


def candidates(X, use_new):
    base = ([c for c in X if c.startswith("A_")] + [c for c in X if c.startswith("b25_5_")] + [c for c in X if c.startswith("D_")] +
            ["R_811_over_58", "R_811_over_25", "I_density", "I_top5_ratio", "I_count_per_max", "I_interval_cv", "R_fpeak_med",
             "R_frac_2_5k", "R_ring_25_58", "R_ring_811_58", "SK_200_3k", "AR_resid"])
    return base + NEW if use_new else base


def tables(X, names):
    from joblib import Parallel, delayed
    out = Parallel(n_jobs=-1)(delayed(features)(n, x) for n, x in zip(names, X))
    rows, acs = [d for d, _ in out], [ac for _, ac in out]
    return build_X(pd.DataFrame(rows)), np.array(acs)


def prep(X, AC, y, tr):
    """AR 잔차 · 결측 대체(최종모델.py 그대로) + H8 보정(p0 = 학습 fold 정상의 합동 비율)"""
    Xc = X.copy()
    r = AC[[i for i in tr if y[i] == 0]].mean(0)
    a = linalg.solve_toeplitz(r[:P], r[1:P + 1])
    Xc["AR_resid"] = np.log(np.clip([1 - 2 * a @ q[1:P + 1] + a @ linalg.toeplitz(q[:P]) @ a for q in AC], 1e-6, None))
    Xc = Xc.fillna(Xc.iloc[tr].median())
    trn = [i for i in tr if y[i] == 0]
    p0 = Xc["_h8k"].iloc[trn].sum() / max(Xc["_h8n"].iloc[trn].sum(), 1)
    Xc["H8_ring_2-4k"] = (Xc["_h8k"] + H8_M * p0) / (Xc["_h8n"] + H8_M)
    return Xc


def select(Xtr, ytr, k=K_FEATURES):
    au = {c: abs(roc_auc_score(ytr, Xtr[c]) - .5) for c in Xtr}
    order = sorted(au, key=au.get, reverse=True)
    C = Xtr.corr().abs()
    sel = []
    for c in order:
        if all(C.loc[c, s] <= R_MAX for s in sel):
            sel.append(c)
    while len(sel) > 2:
        v = np.diag(np.linalg.pinv(np.corrcoef(StandardScaler().fit_transform(Xtr[sel]).T)))
        if v.max() > VIF_MAX:
            sel.pop(int(v.argmax()))
        else:
            break
    return sel[:k]


def threshold(y, p):
    f = np.array([fbeta_score(y, p >= t, beta=2) for t in TS])
    ok = TS[f >= f.max() - THR_TOL]
    return float((ok.min() + ok.max()) / 2)


def bag(Xa, ya, Xb, seed, cand, log=None, forced=()):
    """forced = 선택과 상관없이 항상 붙이는 피처 (p2 구성: H8 · H13)"""
    out = np.zeros(len(Xb))
    for b, (s, _) in enumerate(StratifiedShuffleSplit(N_BAGS, train_size=BAG_FRAC, random_state=seed).split(Xa, ya)):
        Xs, ys = Xa.iloc[s], ya[s]
        fe = select(Xs[cand], ys) + list(forced)
        m = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample", random_state=b, n_jobs=1).fit(Xs[fe], ys)
        out += m.predict_proba(Xb[fe])[:, 1]
        if log is not None:
            log.append(fe)
    return out / N_BAGS


PLUS2 = ["H8_ring_2-4k", "H13_share_2-4k"]


def config(X, cfg):
    """base = 32개 중 10개 · new = 35개 중 10개 · p2 = 32개 중 10개 + H8 · H13 고정 (12개)"""
    return candidates(X, cfg == "new"), (PLUS2 if cfg == "p2" else ())


def fit_predict(X, AC, y, tr, inner_pairs, te, seed, cfg):
    """8.3k 규칙 없음: 임계값 = 배깅 확률의 안쪽 OOF, 판정 = p >= thr"""
    cand, forced = config(X, cfg)
    ytr = y[tr]
    inner = np.zeros(len(tr))
    for j, (a, b) in enumerate(inner_pairs):
        Xi = prep(X.iloc[tr].reset_index(drop=True), AC[tr], ytr, a)
        inner[b] = bag(Xi.iloc[a], ytr[a], Xi.iloc[b], seed + j, cand, forced=forced)
    thr = threshold(ytr, inner)
    Xf = prep(X, AC, y, tr)
    log = []
    p = bag(Xf.iloc[tr], ytr, Xf.iloc[te], seed + 9, cand, log, forced)
    return p, thr, (p >= thr).astype(int), log


def task(X, AC, y, cfg, r, tr, te, pairs, seed):
    p, thr, pr, log = fit_predict(X, AC, y, tr, pairs, te, seed, cfg)
    return cfg, r, te, p, thr, pr, log


def run(train_dir, out_dir, reps=20, cfgs=("base", "new")):
    from joblib import Parallel, delayed
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    Xs, y, names = load_train(train_dir)
    X, AC = tables(Xs, names)
    X.assign(file=names, y=y).to_csv(out_dir / "features.csv", index=False, encoding="utf-8-sig")
    print(f"피처 계산 끝 {time.time() - t0:.0f}초 — {len(cfgs)}구성 {cfgs} × {reps}회 × 바깥 5-fold × 안쪽 5-fold", flush=True)
    tasks = []
    for r in range(reps):
        for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=r).split(np.arange(len(y)), y)):
            pairs = list(StratifiedKFold(5, shuffle=True, random_state=r).split(tr, y[tr]))
            for cfg in cfgs:
                tasks.append((cfg, r, tr, te, pairs, 1000 * r + 10 * k))
    res = Parallel(n_jobs=-1, verbose=5)(delayed(task)(X, AC, y, *t) for t in tasks)
    pred = {c: np.zeros((reps, len(y)), int) for c in cfgs}
    prob = {c: np.zeros((reps, len(y))) for c in cfgs}
    thrs = {c: [] for c in cfgs}
    sel = {c: {} for c in cfgs}
    for cfg, r, te, p, thr, pr, log in res:
        pred[cfg][r, te] = pr
        prob[cfg][r, te] = p
        thrs[cfg].append(thr)
        for fe in log:
            for f in fe:
                sel[cfg][f] = sel[cfg].get(f, 0) + 1
    summary = {"names": names, "y": y.tolist(), "elapsed_s": time.time() - t0}
    for c in cfgs:
        summary[c] = dict(f2=[float(fbeta_score(y, pred[c][r], beta=2)) for r in range(reps)],
                          miss=[int(((pred[c][r] == 0) & (y == 1)).sum()) for r in range(reps)],
                          fa=[int(((pred[c][r] == 1) & (y == 0)).sum()) for r in range(reps)],
                          wrong=(pred[c] != y).sum(0).tolist(), thr=thrs[c],
                          sel={k: v / (reps * 5 * N_BAGS) for k, v in sorted(sel[c].items(), key=lambda kv: -kv[1])})
        np.save(out_dir / f"prob_{c}.npy", prob[c])
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    for c in cfgs:
        s = summary[c]
        print(f"{c}: F2 {np.mean(s['f2']):.3f} ± {np.std(s['f2'], ddof=1):.3f} · 놓침 {np.mean(s['miss']):.2f} · 오경보 {np.mean(s['fa']):.2f}")
    print(f"끝 {time.time() - t0:.0f}초")


def load_folder(folder):
    """라벨 없는 폴더(val · test). 하위 폴더 포함, 숨김 파일 · __MACOSX 제외, 이름순"""
    paths = sorted((p for p in Path(folder).rglob("*.csv") if not p.name.startswith(".") and "__MACOSX" not in p.parts), key=lambda p: p.stem)
    if not paths:
        raise FileNotFoundError(f"{folder} 아래에 csv 가 없다")
    return np.stack([read_signal(p) for p in paths]), [p.stem for p in paths]


def run_predict(train_dir, new_dir, out, cfg="p2"):
    """train 150개 전부로 학습 → 새 폴더 판정 (최종모델.py run_predict 와 같은 분할 · 시드, 규칙만 없음)"""
    t0 = time.time()
    Xt, y, tnames = load_train(train_dir)
    Xn, names = load_folder(new_dir)
    A, ACa = tables(Xt, tnames)
    B, ACb = tables(Xn, names)
    X = pd.concat([A, B], ignore_index=True)
    AC = np.vstack([ACa, ACb])
    yall = np.r_[y, np.zeros(len(names), int)]          # 새 파일 라벨 없음 — prep · 선택은 학습 파일 라벨만 봄
    tr, te = np.arange(len(y)), np.arange(len(y), len(y) + len(names))
    pairs = list(StratifiedKFold(5, shuffle=True, random_state=0).split(tr, y))
    p, thr, pred, log = fit_predict(X, AC, yall, tr, pairs, te, 777, cfg)
    pd.DataFrame(dict(file=names, label=pred)).to_csv(out, index=False, encoding="utf-8-sig")
    pd.DataFrame(dict(file=names, label=pred, prob=np.round(p, 4), threshold=round(thr, 4), near_threshold=(np.abs(p - thr) < 0.05).astype(int))).to_csv(
        Path(out).with_name(Path(out).stem + "_상세.csv"), index=False, encoding="utf-8-sig")
    print(f"[{cfg}] 임계값 {thr:.3f} · 고장 판정 {pred.sum()} / {len(pred)} · 저장 {out} ({time.time() - t0:.0f}초)")


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) >= 4 and a[0] == "예측":
        run_predict(a[1], a[2], a[3], a[4] if len(a) > 4 else "p2")
    elif len(a) >= 1 and a[0] == "피처":           # 피처만 빠르게 확인
        Xs, y, names = load_train(a[1])
        X, AC = tables(Xs, names)
        Xp = prep(X, AC, y, np.arange(len(y)))
        print(Xp[NEW + ["_h8n"]].describe().round(3).to_string())
        for c in NEW:
            print(c, "AUC", round(roc_auc_score(y, Xp[c]), 3), "NaN", int(Xp[c].isna().sum()))
        cand = candidates(X, True)
        C = Xp[cand].corr()
        for c in NEW:
            top = C[c].drop(c).abs().sort_values(ascending=False).head(3)
            print(c, "가장 비슷한 기존 피처:", ", ".join(f"{k} {C.loc[c, k]:+.2f}" for k in top.index))
    else:
        run(a[0], a[1], int(a[2]) if len(a) > 2 else 20, tuple(a[3].split(",")) if len(a) > 3 else ("p2",))
