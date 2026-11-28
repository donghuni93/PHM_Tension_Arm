# %% 최종 후보(모델 10+2)의 판정 경계 그림 (11-28)
# 그림 1 = 확률 축 경계(실제 판정 규칙: 배깅 평균 확률 >= 0.360). train = 팀 CV 20회 OOF 평균 확률, val · test = 최종 모델 확률
# 그림 2 = 충격 기여 × 울림 기여 평면: RF 확률 = 출발점 + 충격 묶음 기여 + 울림 묶음 기여 → 경계는 직선(정확)
#   (처음 시도한 A_segk × H8 단면은 나머지 10개를 train 중앙값에 고정하면 확률이 0.360을 넘는 곳이 없어 경계가 안 보였다 → 경계표.csv에 두 값만 남김)
# 출력: figs/경계_확률축.png · figs/경계_충격울림.png · 경계표.csv · 묶음.txt
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "src").is_dir())
sys.path.insert(0, str(ROOT))
import src.viz  # noqa: F401,E402  (한글 글꼴)
import matplotlib.pyplot as plt  # noqa: E402


CAND = HERE.parents[1] / "최종후보1_10p2" / "자료"                          # 6_TEST_단계/최종후보1_10p2/자료
spec = importlib.util.spec_from_file_location("m10p2", CAND / "7_코드" / "모델_10p2.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
FIG = HERE / "figs"; FIG.mkdir(exist_ok=True)
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#8a8984"
THR = 0.360

# %% 피처: train 150 + val 40 + test 40 (run_predict와 같은 처리, prep은 train만으로 정해짐 — D3)
Xt, y, tn = m.load_train(str(ROOT / "data" / "TeamProject_train_변경"))
Xv, vn = m.load_folder(str(ROOT / "data" / "TeamProject_val" / "val"))
Xs, sn = m.load_folder(str(ROOT / "data" / "TeamProject_test" / "test"))
parts = [m.tables(Z, n) for Z, n in ((Xt, tn), (Xv, vn), (Xs, sn))]
X = pd.concat([p[0] for p in parts], ignore_index=True)
AC = np.vstack([p[1] for p in parts])
n1, n2 = len(y), len(y) + len(vn)
yall = np.r_[y, np.zeros(len(vn) + len(sn), int)]
tr, iv, it = np.arange(n1), np.arange(n1, n2), np.arange(n2, len(X))
Xf = m.prep(X, AC, yall, tr)
cand, forced = m.config(X, "p2")

# %% 2D 단면 격자 + val · test 확률을 최종 모델(seed 777 + 9 = 786, fit_predict의 바깥 배깅과 같음)로 한 번에
XA, YA = "A_segk", "H8_ring_2-4k"
pts = Xf[[XA, YA]]
gx = np.linspace(pts[XA].quantile(0.005) - 0.1, pts[XA].quantile(0.995) + 0.1, 120)
gy = np.linspace(0, max(0.75, pts[YA].max() + 0.03), 120)
GX, GY = np.meshgrid(gx, gy)
base = Xf.iloc[tr].median()
grid = pd.DataFrame(np.repeat(base.to_numpy()[None], GX.size, 0), columns=Xf.columns)
grid[XA], grid[YA] = GX.ravel(), GY.ravel()
Q = pd.concat([grid, Xf.iloc[np.r_[iv, it]]], ignore_index=True)
pq = m.bag(Xf.iloc[tr], y, Q, 786, cand, None, forced)
P = pq[:GX.size].reshape(GX.shape)
p_val, p_test = pq[GX.size:GX.size + len(iv)], pq[GX.size + len(iv):]

# %% train = 팀 CV 20회 OOF 확률 평균 · 틀린 횟수
cvd = CAND / "4_모델비교" / "근거" / "cv_10p2"
S = json.loads((cvd / "summary.json").read_text(encoding="utf-8"))
assert S["names"] == tn
p_tr = np.load(cvd / "prob_p2.npy").mean(0)
wrong = np.array(S["p2"]["wrong"])
thr_cv = np.array(S["p2"]["thr"])

T = pd.concat([pd.DataFrame(dict(set="train", file=tn, label=y, prob=p_tr, wrong20=wrong)),
               pd.DataFrame(dict(set="val", file=vn, label=-1, prob=p_val, wrong20=-1)),
               pd.DataFrame(dict(set="test", file=sn, label=-1, prob=p_test, wrong20=-1))], ignore_index=True)
T["verdict"] = (T.prob >= THR).astype(int)
T[XA], T[YA] = pts[XA].to_numpy(), pts[YA].to_numpy()
T.round(4).to_csv(HERE / "경계표.csv", index=False, encoding="utf-8-sig")

# %% 그림 1: 확률 축 경계
rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(11, 4.6))
rows = {"train\n(CV 20회 평균)": 2, "val": 1, "test": 0}
ax.axvspan(thr_cv.min(), thr_cv.max(), color=MUTED, alpha=0.12, lw=0)
ax.axvline(THR, color=INK, lw=1.5)
ax.text(THR, 2.62, f" 임계값 {THR:.3f}", color=INK, fontsize=9, va="bottom")
ax.text(thr_cv.max(), -0.62, f" CV fold 임계값 범위 {thr_cv.min():.2f}–{thr_cv.max():.2f}", color=MUTED, fontsize=8, va="bottom")
for name, r in rows.items():
    D = T[T.set == name.split("\n")[0]]
    j = r + rng.uniform(-0.28, 0.28, len(D))
    if r == 2:
        for lab, c, mk in ((0, BLUE, "o"), (1, ORANGE, "^")):
            k = (D.label == lab).to_numpy()
            ax.scatter(D.prob[k], j[k], s=34, c=c, marker=mk, edgecolors="white", linewidths=0.8, zorder=3,
                       label="train 정상" if lab == 0 else "train 고장")
        for (_, rr), jj in zip(D.iterrows(), j):
            if rr.wrong20 >= 10:
                ax.annotate(rr.file.replace("nor_", "N").replace("abn_", "A") + f" ({rr.wrong20})", (rr.prob, jj), fontsize=7.5,
                            color=INK, xytext=(3, 4), textcoords="offset points")
    else:
        c = np.where(D.verdict == 1, ORANGE, BLUE)
        ax.scatter(D.prob, j, s=34, c=c, marker="D", edgecolors="white", linewidths=0.8, zorder=3)
        for (_, rr), jj in zip(D.iterrows(), j):
            if abs(rr.prob - THR) < 0.05:
                ax.annotate(rr.file.split("_")[1], (rr.prob, jj), fontsize=7.5, color=INK, xytext=(3, 4), textcoords="offset points")
ax.scatter([], [], s=34, c=MUTED, marker="D", label="val · test (색 = 모델 판정)")
ax.set_yticks(list(rows.values()), list(rows.keys()))
ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.7, 2.8)
ax.set_xlabel("배깅 평균 고장 확률")
ax.set_title("최종 후보(10+2)의 판정 경계 — 확률 ≥ 0.360이면 고장", loc="left", fontsize=11)
ax.grid(axis="x", color="#e6e5e0", lw=0.6); ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, fontsize=8.5)
fig.tight_layout(); fig.savefig(FIG / "경계_확률축.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# %% 그림 2: 충격 기여 × 울림 기여 평면 (정확한 경계 = 직선)
# RF 확률 = 출발점 + 피처별 기여 합(팀 뷰어_데이터.py contrib, 나무 경로 분해). 피처를 충격 · 울림 두 묶음으로 나누면
# p = bias + C충격 + C울림 → 경계 p = 0.360 은 C충격 + C울림 = 0.360 − bias 인 직선
vspec = importlib.util.spec_from_file_location("viewer", CAND / "7_코드" / "뷰어_데이터.py")
V = importlib.util.module_from_spec(vspec); vspec.loader.exec_module(V)
IMPACT_KEYS = ("segk", "kurt", "crest", "SK_", "D_nimp", "I_")      # 부딪힘 F(t): 뾰족함 · 횟수 · 밀도
def group(f):
    return "충격" if any(k in f for k in IMPACT_KEYS) else "울림"     # 나머지(R_ · AR_resid · H8 · H13 · A_er · hj · centroid · rms) = 구조물 h(t)

def two_axes(C, n):
    G = {"충격": np.zeros(n), "울림": np.zeros(n)}
    for f, c in C.items():
        G[group(f)] += c
    return G["충격"], G["울림"]

# val · test: 최종 모델(train 150, seed 786)
models = V.bag_models(Xf.iloc[tr], y, 786, cand, forced)
bias, C, p_chk = V.contrib(models, Xf.iloc[np.r_[iv, it]])
ci, cr = two_axes(C, len(p_chk))
used = sorted({f for fe, _ in models for f in fe})
# train: 5-fold OOF (fold마다 prep · 배깅을 학습 fold로 다시, fold 출발점 차이는 울림 축에 더해 같은 직선에 맞춤)
ci_tr, cr_tr, p_oof = np.zeros(n1), np.zeros(n1), np.zeros(n1)
for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(tr, y):
    Xk = m.prep(X.iloc[tr].reset_index(drop=True), AC[tr], y, a)
    mk_ = V.bag_models(Xk.iloc[a], y[a], 786, cand, forced)
    bk, Ck, pk = V.contrib(mk_, Xk.iloc[b])
    ci_tr[b], cr_tr[b] = two_axes(Ck, len(b))
    cr_tr[b] += bk - bias
    p_oof[b] = pk

fig, axs = plt.subplots(1, 3, figsize=(15, 5.0), sharex=True, sharey=True)
allx, ally = np.r_[ci, ci_tr], np.r_[cr, cr_tr]
lo, hi = min(allx.min(), ally.min()) - 0.05, max(allx.max(), ally.max()) + 0.05
xs = np.array([lo, hi])
sets = [("train", ci_tr, cr_tr, y, p_oof), ("val", ci[:len(iv)], cr[:len(iv)], None, p_chk[:len(iv)]),
        ("test", ci[len(iv):], cr[len(iv):], None, p_chk[len(iv):])]
fnames = {"train": tn, "val": vn, "test": sn}
for ax, (name, cx, cy, lab, pp) in zip(axs, sets):
    ax.fill_between(xs, THR - bias - xs, hi, color=ORANGE, alpha=0.07, lw=0)
    ax.fill_between(xs, lo, THR - bias - xs, color=BLUE, alpha=0.07, lw=0)
    ax.plot(xs, THR - bias - xs, color=INK, lw=1.4)
    ax.axhline(0, color=MUTED, lw=0.6); ax.axvline(0, color=MUTED, lw=0.6)
    if lab is not None:
        for l_, c, mk in ((0, BLUE, "o"), (1, ORANGE, "^")):
            k = lab == l_
            ax.scatter(cx[k], cy[k], s=30, c=c, marker=mk, edgecolors="white", linewidths=0.8, zorder=3)
        wr = (pp >= THR) != (lab == 1)
        ax.scatter(cx[wr], cy[wr], s=90, facecolors="none", edgecolors=INK, linewidths=1.2, zorder=4)
        for i in np.flatnonzero(wr):
            ax.annotate(fnames[name][i].replace("nor_", "N").replace("abn_", "A"), (cx[i], cy[i]), fontsize=7.5, xytext=(5, 3),
                        textcoords="offset points", color=INK)
        ax.set_title(f"train 5-fold OOF (색 · 모양 = 실제 라벨, 검은 원 = 틀림 {int(wr.sum())}개)", fontsize=9.5, loc="left")
    else:
        v_ = pp >= THR
        for c, mk, k in ((BLUE, "o", ~v_), (ORANGE, "^", v_)):
            ax.scatter(cx[k], cy[k], s=30, c=c, marker=mk, edgecolors="white", linewidths=0.8, zorder=3)
        for i in np.flatnonzero(np.abs(pp - THR) < 0.05):
            ax.annotate(fnames[name][i].split("_")[1], (cx[i], cy[i]), fontsize=7.5, xytext=(4, 3), textcoords="offset points", color=INK)
        ax.set_title(f"{name} (색 · 모양 = 최종 모델 판정, 번호 = 경계 ±0.05)", fontsize=9.5, loc="left")
    ax.set_xlabel("충격 묶음 기여 (구간 첨도 · 첨도 · 충격 수 · 밀도)")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
axs[0].set_ylabel("울림 묶음 기여 (R_ 울림 · AR 잔차 · H8 · H13 …)")
fig.suptitle(f"충격 × 울림 기여 평면 — 확률 = 출발점 {bias:.3f} + 충격 기여 + 울림 기여, 검은 직선 = 확률 0.360(정확한 경계), 주황 쪽 = 고장",
             x=0.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(FIG / "경계_충격울림.png", dpi=150, bbox_inches="tight"); plt.close(fig)
(HERE / "묶음.txt").write_text("최종 모델이 쓴 피처 → 묶음\n" + "\n".join(f"{f}\t{group(f)}" for f in used) +
                             f"\n\n출발점 {bias:.4f} · 기여 분해 확률과 배깅 확률 최대 차이 {np.abs(p_chk - pq[GX.size:]).max():.2e}"
                             f"\ntrain OOF 틀림: " + ", ".join(np.array(tn)[(p_oof >= THR) != (y == 1)]) + "\n", encoding="utf-8")

chk = pd.read_csv(CAND / "6_최종·제출" / "제출" / "submission_test_10p2_상세.csv", encoding="utf-8-sig")
(HERE / "확인.txt").write_text(f"test 판정 일치 {int((chk.label.to_numpy() == T[T.set == 'test'].verdict.to_numpy()).sum())}/40 · "
                              f"val 고장 {int(T[T.set == 'val'].verdict.sum())} · test 고장 {int(T[T.set == 'test'].verdict.sum())}\n", encoding="utf-8")
print("done")
