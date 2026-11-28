"""모델 10+2 뷰어용 데이터 → <결과 폴더>/뷰어_데이터.json

  1) train 150개 전부로 학습 (모델_10p2.py run_predict 와 같은 분할 · 시드)
  2) val · test 판정 + 파일별 피처 기여도 (나무마다 분기에서 고장 확률이 바뀐 몫을 피처별로 합산 → 출발점 + 합 = 확률)
  3) 교차검증 결과(summary.json · prob_*.npy) · 피처 값 · PSD · 충격 울림을 같이 담음

사용: python 뷰어_데이터.py <train 폴더> <결과 폴더> <cfg> <기준선 결과 폴더> val=<폴더>,<기존 상세 csv> test=<폴더>,<기존 상세 csv>
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pandas as pd
from scipy import signal
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

import 모델_10p2 as E


def load_folder(folder):
    paths = sorted((p for p in Path(folder).rglob("*.csv") if not p.name.startswith(".") and "__MACOSX" not in p.parts), key=lambda p: p.stem)
    return np.stack([E.read_signal(p) for p in paths]), [p.stem for p in paths]


def bag_models(Xa, ya, seed, cand, forced=()):
    out = []
    for b, (s, _) in enumerate(StratifiedShuffleSplit(E.N_BAGS, train_size=E.BAG_FRAC, random_state=seed).split(Xa, ya)):
        Xs, ys = Xa.iloc[s], ya[s]
        fe = E.select(Xs[cand], ys) + list(forced)
        m = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample", random_state=b, n_jobs=-1).fit(Xs[fe], ys)
        out.append((fe, m))
    return out


def contrib(models, Xb):
    """반환: bias(스칼라), C (파일 × 피처 dict), p (확률). bias + C 합 = p"""
    n = len(Xb)
    C = {}
    bias, p = 0.0, np.zeros(n)
    for fe, m in models:
        A = Xb[fe].values.astype(np.float32)
        for est in m.estimators_:
            t = est.tree_
            v = t.value[:, 0, 1] / t.value[:, 0, :].sum(1)
            bias += v[0]
            path = est.decision_path(A).tocsr()
            for i in range(n):
                nodes = path.indices[path.indptr[i]:path.indptr[i + 1]]
                nodes = np.sort(nodes)                      # 부모 번호 < 자식 번호
                for a, b in zip(nodes[:-1], nodes[1:]):
                    k = fe[t.feature[a]]
                    C.setdefault(k, np.zeros(n))[i] += v[b] - v[a]
                p[i] += v[nodes[-1]]
    T = sum(len(m.estimators_) for _, m in models)
    return bias / T, {k: c / T for k, c in C.items()}, p / T


def signal_parts(raw):
    """PSD(log10, 50 Hz 칸) · 충격 울림(직후 8 ms 주 주파수, 크기) · 5 ms 최대 |진폭| 포락선"""
    x = raw - raw.mean()
    f, P8 = signal.welch(x, fs=E.FS, nperseg=8192)
    edges = np.arange(0, 12501, 50)
    psd = [float(np.log10(P8[(f >= a) & (f < b)].mean())) for a, b in zip(edges[:-1], edges[1:])]
    xh = signal.sosfiltfilt(E.SOS["hp10"], x)
    w = E.ar_whiten(xh)[E.TR:-E.TR]
    sig = np.median(np.abs(w)) / 0.6745
    pk, pr = signal.find_peaks(np.abs(w), height=8 * sig, distance=250)
    xs = xh[E.TR:-E.TR]
    fr = np.fft.rfftfreq(1024, 1 / E.FS)
    m = (fr >= 1000) & (fr < 12000)
    ring = []
    for p0, a in zip(pk, pr["peak_heights"] / sig):
        seg = xs[p0 + E.P:p0 + E.P + E.H8_WIN]
        if len(seg) < E.H8_WIN:
            continue
        Sp = np.abs(np.fft.rfft(seg * np.hanning(E.H8_WIN), 1024)) ** 2
        ring.append([round(float((p0 + E.P) / E.FS + E.TR / E.FS), 4), round(float(fr[m][Sp[m].argmax()] / 1000), 3), round(float(a), 1)])
    x2 = signal.sosfiltfilt(E.SOS["hp200"], x)
    env = np.abs(x2[:len(x2) // 125 * 125]).reshape(-1, 125).max(1)
    return psd, ring, [round(float(v), 4) for v in env]


META = {
    "new": dict(added=E.NEW, nfeat=35, title="새 모델 — RF 배깅 + 새 피처 3개 (8.3k 규칙 없음)", short="RF 배깅 + H8 · H13 · H3",
                how="후보 35개(기존 32 + H8 · H13 · H3) 중 뽑을 때마다 10개 선택"),
    "p2": dict(added=E.PLUS2, nfeat=12, title="새 모델 — RF 배깅 10개 선택 + H8 · H13 고정 (8.3k 규칙 없음)", short="10개 선택 + H8 · H13 고정",
               how="기존 후보 32개 중 뽑을 때마다 10개 선택 + H8 · H13 은 항상 추가 → 12개"),
    "base": dict(added=[], nfeat=32, title="기존 코드 (최종모델.py) — RF 배깅, 8.3k 규칙 없음", short="기존 코드 · 규칙 없음",
                 how="최종모델.py 그대로 후보 32개 중 뽑을 때마다 10개를 선택", cmp="10+2 (10개 선택 + H8 · H13 고정)", cmpShort="10+2",
                 eff="10+2 대비", cmp_cfg="p2"),
}


def main(train_dir, res_dir, cfg, base_dir, set_args):
    """set_args = ["val=<폴더>,<기존 최종 상세 csv>", "test=<폴더>,<기존 최종 상세 csv>"]
    학습은 한 번(train 150개), 세트마다 같은 모델 · 같은 임계값으로 판정"""
    res_dir = Path(res_dir)
    added = META[cfg]["added"]
    out_dir = Path(next((s.split("=", 1)[1] for s in set_args if s.startswith("out=")), res_dir))
    sets = [(s.split("=", 1)[0],) + tuple(s.split("=", 1)[1].split(",")) for s in set_args if not s.startswith("out=")]
    Xt_sig, y, tnames = E.load_train(train_dir)
    A, ACa = E.tables(Xt_sig, tnames)
    sig, names, tabs, acs = {}, {}, [A], [ACa]
    for key, folder, _ in sets:
        sig[key], names[key] = load_folder(folder)
        Bk, ACk = E.tables(sig[key], names[key])
        tabs.append(Bk); acs.append(ACk)
    X = pd.concat(tabs, ignore_index=True)
    AC = np.vstack(acs)
    n_new = len(X) - len(y)
    yall = np.r_[y, np.zeros(n_new, int)]             # 새 파일 라벨 없음 — prep · 선택은 학습 파일 라벨만 봄
    tr = np.arange(len(y))
    cand, forced = E.config(X, cfg)

    # 임계값: 학습 150개 안쪽 5-fold OOF (run_predict 와 같은 분할 · 시드)
    pairs = list(StratifiedKFold(5, shuffle=True, random_state=0).split(tr, y))
    inner = np.zeros(len(tr))
    for j, (a, b) in enumerate(pairs):
        Xi = E.prep(X.iloc[tr].reset_index(drop=True), AC[tr], y, a)
        inner[b] = E.bag(Xi.iloc[a], y[a], Xi.iloc[b], 777 + j, cand, forced=forced)
    thr = E.threshold(y, inner)
    Xf = E.prep(X, AC, yall, tr)
    models = bag_models(Xf.iloc[tr], y, 777 + 9, cand, forced)
    used = sorted({k for fe, _ in models for k in fe}, key=lambda k: -sum(k in fe for fe, _ in models))

    # 뷰어의 "new" = 이 구성 (res_dir), "base" = 비교 구성 (base_dir 의 cmp_cfg, 기본 base). 둘 다 같은 분할 · 시드
    cmpk = META[cfg].get("cmp_cfg", "base")
    S0 = json.loads((res_dir / "summary.json").read_text(encoding="utf-8"))
    Sc = json.loads((Path(base_dir) / "summary.json").read_text(encoding="utf-8"))
    S = {"names": S0["names"], "y": S0["y"], "base": Sc[cmpk], "new": S0[cfg]}
    pb, pn = np.load(Path(base_dir) / f"prob_{cmpk}.npy"), np.load(res_dir / f"prob_{cfg}.npy")
    Xtr = Xf.iloc[tr]
    pool = list(dict.fromkeys(list(cand) + list(forced)))
    show = list(dict.fromkeys(used + added))
    vals = {k: [None if pd.isna(v) else round(float(v), 5) for v in Xtr[k]] for k in show}
    aucs = {k: round(float(roc_auc_score(y, Xtr[k])), 3) for k in pool}
    corr = Xtr[pool].corr()
    near = {k: [[c, round(float(corr.loc[k, c]), 3)] for c in corr[k].drop(k).abs().sort_values(ascending=False).index[:4]] for k in added}

    out_sets, start = {}, len(y)
    for key, folder, old_csv in sets:
        te = np.arange(start, start + len(names[key])); start += len(te)
        Xk = Xf.iloc[te].reset_index(drop=True)
        bias, C, p = contrib(models, Xk)
        pred = (p >= thr).astype(int)
        pchk = np.mean([m.predict_proba(Xk[fe])[:, 1] for fe, m in models], 0)
        print(f"[{key}] 임계값 {thr:.3f} · 고장 {pred.sum()} / {len(pred)} · 기여도 합 검산 {np.abs(bias + sum(C.values()) - p).max():.1e} · predict_proba 와 차이 {np.abs(pchk - p).max():.1e}")
        old = pd.read_csv(old_csv, encoding="utf-8-sig").set_index("file")
        ks = sig[key]
        out_sets[key] = dict(old_thr=float(old.threshold.iloc[0]), files=[
            dict(name=n, prob=round(float(p[i]), 4), label=int(pred[i]),
                 contrib={k: round(float(C[k][i]), 4) for k in C},
                 vals={k: (None if pd.isna(Xk[k].iloc[i]) else round(float(Xk[k].iloc[i]), 5)) for k in show},
                 old_label=int(old.loc[n, "label"]), old_prob=float(old.loc[n, "prob"]), old_rule83=int(old.loc[n, "rule83"]),
                 P83=float(old.loc[n, "P83"]), W83=float(old.loc[n, "W83"]),
                 **dict(zip(("psd", "ring", "env"), signal_parts(ks[i])))) for i, n in enumerate(names[key])])
    tsig = [signal_parts(x) for x in Xt_sig]
    D = dict(
        thr=thr, bias=bias, used=used, sel_final={k: sum(k in fe for fe, _ in models) for k in used},
        new=added, meta={k: v for k, v in META[cfg].items() if k != "added"}, forced=list(forced), aucs=aucs, near=near, cv=S,
        cv_prob_base=pb.mean(0).round(4).tolist(), cv_prob_new=pn.mean(0).round(4).tolist(),
        train=[dict(name=n, y=int(yy), psd=s[0], ring=s[1], env=s[2]) for n, yy, s in zip(tnames, y, tsig)],
        vals=vals, sets=out_sets,
    )
    if cfg == "base":
        n, b = S["new"], S["base"]
        f2n, f2b = np.mean(n["f2"]), np.mean(b["f2"])
        d = np.array(n["f2"]) - np.array(b["f2"])
        D["meta"]["summary"] = (f"<b>최종모델.py 에서 8.3k 규칙만 끈 모델입니다</b> (피처 · 선택 · RF · 분할 · 시드 그대로, 임계값도 규칙 없이 다시 정함 → {thr:.3f}). "
                                f"같은 분할 20회 F2 {f2n:.3f} — 규칙이 있던 기존 최종(0.956)보다 낮고, A002 를 20회 모두 놓칩니다. "
                                f"10+2 와 비교하면 F2 {f2b:.3f} 로 평균이 같고(차이 {d.mean():+.3f}), 반복별로는 이 모델이 {(d > 1e-9).sum()}회 높고 {(d < -1e-9).sum()}회 낮습니다. "
                                f"놓친 고장 {np.mean(n['miss']):.2f} vs {np.mean(b['miss']):.2f} / 회 · 오경보 {np.mean(n['fa']):.2f} vs {np.mean(b['fa']):.2f} / 회.")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "뷰어_데이터.json").write_text(json.dumps(D, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("저장", out_dir / "뷰어_데이터.json")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], a[3], a[4:])
