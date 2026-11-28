# %% [markdown]
# T-3: 최종 후보 10+2의 피처로 본 t-SNE · abn_002형 찾기 · 부딪힘 횟수 기여도 (11-28)
# - 피처 = 10+2 최종 모델(train 150 전체, 뽑기 10번)이 한 번이라도 쓴 15열(선택 13 + H8 · H13 고정). 계산은 팀 코드 모델_10p2.py 함수 그대로
#   (tables → prep: AR 잔차 · 결측 대체 · H8 보정은 train만 보고 정함)
# - 눈금 = train 정상 중앙 · 강건 sd (src.exp2util.map_scale과 같은 식), ±20에서 자름. t-SNE perplexity 30, seed 3개 중 KL 최소
# - train · val · test 230개를 한 번에 펼친다. 이웃 = 원래 15열 공간에서 가까운 train 5개 (t-SNE 평면 거리는 믿지 않는다)
# - 판정 = 10+2 제출 사본(최종후보1_10p2/자료/6_최종·제출/제출/*_상세.csv). 다시 학습하지 않는다
# - abn_002형: 8.20–8.45 kHz 봉우리 돌출 P83 · 폭 W83 · 포락 첨도 K83(src.final 정의) + 돌출 곡선 상관 + 조용함(최대 ÷ 바탕)
# - 부딪힘 횟수 기여도: 뷰어_데이터.json의 test 파일별 기여도(나무 경로 분해) 중 D_nimp · I_density
# - 출력: figs/01_tSNE_test.png · 02_tSNE_val.png · 03_tSNE_전체.png · 이웃_val_test.csv · abn002_유사.csv · 부딪힘횟수_기여.csv · 요약.txt
#   conda run -n qe-phm python 6_TEST_단계/T-1_10p2_tSNE/자료/run.py   (약 3분)
# %% 설정
import json
import os
import sys

HERE = os.path.abspath(os.path.dirname(__file__) if "__file__" in dir() else ".")
ROOT = HERE
while not os.path.isdir(os.path.join(ROOT, "src")) and os.path.dirname(ROOT) != ROOT:
    ROOT = os.path.dirname(ROOT)
sys.path.insert(0, ROOT)
M10 = os.path.join(ROOT, "6_TEST_단계", "최종후보1_10p2", "자료")
sys.path.insert(0, os.path.join(M10, "7_코드"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import welch
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

import 모델_10p2 as m10  # noqa: E402
from src import viz  # noqa: F401,E402  (한글 글꼴)
from src.final import kurt83  # noqa: E402

DATA = next(d for d in ("2_data", "data") if os.path.isdir(os.path.join(ROOT, d, "TeamProject_test")))   # 이 PC는 data/
FIG = os.path.join(HERE, "figs")
os.makedirs(FIG, exist_ok=True)
NOR, ABN, GRAY, INK = "#2a78d6", "#eb6834", "#d4d4d4", "#333333"
K_NB = 5

# %% 데이터 · 피처 15열
D = json.load(open(os.path.join(M10, "4_모델비교", "근거", "cv_10p2", "뷰어_데이터.json"), encoding="utf-8"))
COLS = D["used"]
Xt, y, tn = m10.load_train(os.path.join(ROOT, DATA, "TeamProject_train_변경"))
Xv, vn = m10.load_folder(os.path.join(ROOT, DATA, "TeamProject_val", "val"))
Xs, sn = m10.load_folder(os.path.join(ROOT, DATA, "TeamProject_test", "test"))
nt, nv, ns = len(tn), len(vn), len(sn)
parts = [m10.tables(Xa, na) for Xa, na in ((Xt, tn), (Xv, vn), (Xs, sn))]
X = pd.concat([p[0] for p in parts], ignore_index=True)
AC = np.vstack([p[1] for p in parts])
Xc = m10.prep(X, AC, np.r_[y, np.zeros(nv + ns, int)], np.arange(nt))
A = Xc[COLS].values.astype(float)
ref = A[:nt][y == 0]
med = np.median(ref, 0)
sc = np.maximum(1.4826 * np.median(np.abs(ref - med), 0), 0.5 * ref.std(0)) + 1e-9
Z = np.clip((A - med) / sc, -20, 20)

# %% t-SNE
runs = []
for s in range(3):
    t = TSNE(2, perplexity=30, init="random", random_state=s, learning_rate="auto")
    E_ = t.fit_transform(Z)
    runs.append((float(t.kl_divergence_), E_))
KL, E = min(runs, key=lambda r: r[0])
Et, Ev, Es = E[:nt], E[nt:nt + nv], E[nt + nv:]

# %% 판정 · 이웃 표
SUB = os.path.join(M10, "6_최종·제출", "제출")
pv = pd.read_csv(os.path.join(SUB, "submission_val_10p2_상세.csv"), encoding="utf-8-sig").set_index("file")
ps = pd.read_csv(os.path.join(SUB, "submission_test_10p2_상세.csv"), encoding="utf-8-sig").set_index("file")
lv, ls = pv.loc[vn, "label"].values, ps.loc[sn, "label"].values
nn = NearestNeighbors(n_neighbors=K_NB).fit(Z[:nt])
d_tt, _ = NearestNeighbors(n_neighbors=2).fit(Z[:nt]).kneighbors(Z[:nt])
D_TT = float(np.median(d_tt[:, 1]))                         # train끼리 가장 가까운 거리의 중앙값 (기준)
rows, NB = [], {}
for key, names, off, lab, P in (("val", vn, nt, lv, pv), ("test", sn, nt + nv, ls, ps)):
    d, idx = nn.kneighbors(Z[off:off + len(names)])
    NB[key] = idx
    for i, n in enumerate(names):
        rows.append(dict(set=key, file=n, label=int(lab[i]), prob=float(P.loc[n, "prob"]), nb_abn=int(y[idx[i]].sum()),
                         nb=" ".join(tn[j] for j in idx[i]), d1=round(float(d[i, 0]), 2), d1_rel=round(float(d[i, 0]) / D_TT, 2)))
R = pd.DataFrame(rows)
R.to_csv(os.path.join(HERE, "이웃_val_test.csv"), index=False, encoding="utf-8-sig")


# %% 이름표 배치: 점 · 다른 이름표와 겹치지 않는 자리를 가까운 순으로 찾는다. 멀리 놓이면 가는 연결선
def place_labels(ax, items, obstacles_xy, fs=7.5, pt_px=5):
    """items = [(x, y, 글, 색, 굵게)] 우선순위 순. 반환 = 못 놓은 글 목록"""
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    tr = ax.transData
    ax_bb = ax.get_window_extent(rend)
    obs = [(px - pt_px, py - pt_px, px + pt_px, py + pt_px) for px, py in tr.transform(obstacles_xy)]
    placed, failed = [], []
    dirs = [(1, .4), (1, -.4), (-1, .4), (-1, -.4), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1), (1, 0), (-1, 0)]

    def hit(b, boxes):
        return any(not (b[2] < o[0] or b[0] > o[2] or b[3] < o[1] or b[1] > o[3]) for o in boxes)

    for x0, y0, s, col, bold in items:
        px, py = tr.transform((x0, y0))
        tmp = ax.text(0, 0, s, fontsize=fs, weight="bold" if bold else "normal")
        bb = tmp.get_window_extent(rend)
        w, h = bb.width, bb.height
        tmp.remove()
        best = None
        for r in (7, 13, 20, 28, 38, 50):
            for dx, dy in dirs:
                cx, cy = px + dx * r, py + dy * r
                x1 = cx if dx > 0 else (cx - w if dx < 0 else cx - w / 2)
                y1 = cy if dy > 0 else (cy - h if dy < 0 else cy - h / 2)
                b = (x1 - 1, y1 - 1, x1 + w + 1, y1 + h + 1)
                if b[0] < ax_bb.x0 or b[2] > ax_bb.x1 or b[1] < ax_bb.y0 or b[3] > ax_bb.y1:
                    continue
                own = (px - pt_px, py - pt_px, px + pt_px, py + pt_px)
                if not hit(b, placed) and not hit(b, [o for o in obs if o != own]):
                    best = (b, r)
                    break
            if best:
                break
        if best is None:
            failed.append(s)
            continue
        b, r = best
        placed.append(b)
        lx, ly = ax.transData.inverted().transform(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2))
        ax.text(lx, ly, s, fontsize=fs, color=col, weight="bold" if bold else "normal", ha="center", va="center", zorder=6)
        if r >= 20:
            ex, ey = ax.transData.inverted().transform((min(max(px, b[0]), b[2]), min(max(py, b[1]), b[3])))
            ax.plot([x0, ex], [y0, ey], color="#999", lw=.6, zorder=1)
    return failed


def short(n):
    return n.replace("abn_", "A").replace("nor_", "N").replace("test_", "").replace("val_", "")


def frame(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_color("#ccc")


# %% 그림 1 · 2: test 중심 · val 중심 (이웃 train만 색, 나머지 회색)
def focus_fig(key, Ek, names, lab, fname):
    idx = NB[key]
    hot = np.zeros(nt, bool); hot[np.unique(idx)] = True
    first = set(idx[:, 0])                               # 어느 파일의 가장 가까운 train → 이름표
    fig, ax = plt.subplots(figsize=(13, 10))
    others = E[[i for i in range(nt + nv + ns) if not (nt <= i < nt + nv and key == "val") and not (i >= nt + nv and key == "test") and i >= nt]]
    ax.scatter(*Et[~hot].T, s=16, color=GRAY, lw=0, zorder=2, label="train (어느 파일의 이웃도 아님)")
    ax.scatter(*others.T, s=12, color="#ececec", marker="s", lw=0, zorder=1, label=f"{'test' if key == 'val' else 'val'} (참고)")
    ax.scatter(*Et[hot & (y == 0)].T, s=34, color=NOR, alpha=.85, lw=0, zorder=3, label=f"train 정상 · 이웃 ({(hot & (y == 0)).sum()})")
    ax.scatter(*Et[hot & (y == 1)].T, s=40, color=ABN, lw=0, zorder=3, label=f"train 고장 · 이웃 ({(hot & (y == 1)).sum()})")
    ax.scatter(*Ek[lab == 0].T, s=90, marker="^", facecolor="white", edgecolor=NOR, lw=1.8, zorder=4, label=f"{key} → 정상 판정 ({(lab == 0).sum()})")
    ax.scatter(*Ek[lab == 1].T, s=90, marker="^", facecolor=ABN, edgecolor=ABN, lw=1.8, zorder=4, label=f"{key} → 고장 판정 ({(lab == 1).sum()})")
    frame(ax)
    ax.legend(fontsize=9, loc="lower left", framealpha=.95)
    obstacles = np.vstack([Et, Ek])
    items = [(Ek[i, 0], Ek[i, 1], short(n), ABN if lab[i] else NOR, True) for i, n in enumerate(names)]
    items += [(Et[j, 0], Et[j, 1], short(tn[j]), "#555", False) for j in sorted(first)]
    failed = place_labels(ax, items, obstacles)
    ax.set_title(f"{key} 40개와 가장 닮은 train — 색칠한 train = {key} 파일의 가까운 train {K_NB}개(원래 15열 공간)에 한 번이라도 든 파일, "
                 f"이름표 = 가장 가까운 train\n▲ 채움 = 10+2 고장 판정 · △ 빈칸 = 정상 판정 · 숫자 = {key} 파일 번호",
                 fontsize=10, loc="left")
    fig.suptitle(f"t-SNE · 최종 후보 10+2의 피처 {len(COLS)}열 · train · val · test 230개를 한 번에 펼침 (perplexity 30, KL {KL:.2f})",
                 x=.01, ha="left", fontsize=11.5, weight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname), dpi=140)
    plt.close(fig)
    return failed


fail1 = focus_fig("test", Es, sn, ls, "01_tSNE_test.png")
fail2 = focus_fig("val", Ev, vn, lv, "02_tSNE_val.png")

# %% 그림 3: 전체 (train 라벨 색 · val □ · test △, 판정 색)
KEY_TR = ["abn_002", "abn_029", "abn_022", "abn_015", "abn_016", "abn_006", "abn_010", "nor_073", "nor_059", "nor_065", "nor_116", "nor_106", "nor_054"]
fig, ax = plt.subplots(figsize=(15, 11))
ax.scatter(*Et[y == 0].T, s=26, color=NOR, alpha=.45, lw=0, zorder=2, label=f"train 정상 ({(y == 0).sum()})")
ax.scatter(*Et[y == 1].T, s=34, color=ABN, alpha=.75, lw=0, zorder=2, label=f"train 고장 ({(y == 1).sum()})")
for Ek, lab, mk, key in ((Ev, lv, "s", "val"), (Es, ls, "^", "test")):
    ax.scatter(*Ek[lab == 0].T, s=70, marker=mk, facecolor="white", edgecolor=NOR, lw=1.6, zorder=4, label=f"{key} → 정상 판정 ({(lab == 0).sum()})")
    ax.scatter(*Ek[lab == 1].T, s=70, marker=mk, facecolor="white", edgecolor=ABN, lw=1.9, zorder=4, label=f"{key} → 고장 판정 ({(lab == 1).sum()})")
frame(ax)
ax.legend(fontsize=9, loc="lower left", framealpha=.95)
items = [(Es[i, 0], Es[i, 1], "t" + short(n), ABN if ls[i] else NOR, True) for i, n in enumerate(sn)]
items += [(Ev[i, 0], Ev[i, 1], "v" + short(n), ABN if lv[i] else NOR, False) for i, n in enumerate(vn)]
items += [(Et[tn.index(f_), 0], Et[tn.index(f_), 1], short(f_), INK, True) for f_ in KEY_TR]
fail3 = place_labels(ax, items, E, fs=7)
ax.set_title("모든 데이터 — 점 = train(라벨 색) · □ = val · △ = test (테두리 색 = 10+2 판정) · 이름표 t000 = test, v000 = val, A/N = train 고장/정상",
             fontsize=10, loc="left")
fig.suptitle(f"t-SNE · 최종 후보 10+2의 피처 {len(COLS)}열 · 230개 전체 (perplexity 30, KL {KL:.2f})", x=.01, ha="left", fontsize=11.5, weight="bold")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "03_tSNE_전체.png"), dpi=140)
plt.close(fig)

# %% abn_002형 찾기 (8.3 kHz 봉우리 · 돌출 곡선 · 조용함)
Xall = np.vstack([Xt, Xv, Xs])
Xa = Xall - Xall.mean(1, keepdims=True)
f, Pw = welch(Xa, fs=25000, nperseg=8192)
Sm = uniform_filter1d(np.log10(Pw), max(1, int(round(55 / (f[1] - f[0])))), axis=1)
PR = Sm - median_filter(Sm, size=(1, int(round(1200 / (f[1] - f[0])))), mode="nearest")


def peak(lo, hi):
    band = (f >= lo) & (f < hi)
    ia = np.flatnonzero(band)
    Pk, W, Fk = PR[:, band].max(1), np.zeros(len(PR)), np.zeros(len(PR))
    for i in range(len(PR)):
        k = ia[PR[i, band].argmax()]
        h = PR[i, k] / 2
        l = r = k
        while l > 0 and PR[i, l - 1] >= h:
            l -= 1
        while r < PR.shape[1] - 1 and PR[i, r + 1] >= h:
            r += 1
        W[i], Fk[i] = f[r] - f[l], f[k]
    return Pk, W, Fk


P83, W83, F83 = peak(8200, 8450)
sig = np.median(np.abs(Xa), 1) / 0.6745
S = pd.DataFrame(dict(set=["train"] * nt + ["val"] * nv + ["test"] * ns, file=tn + vn + sn, y=list(y) + [-1] * (nv + ns),
                      P83=P83, W83=W83, F83=F83, K83=kurt83(Xa), max_over_bg=np.abs(Xa).max(1) / sig))
S["peak83"] = ((S.P83 >= 0.75) & (S.W83 >= 150)).astype(int)
i0 = tn.index("abn_002")
for nm, (lo, hi) in {"r_8k": (7800, 9200), "r_all": (1000, 11000)}.items():
    mm = (f >= lo) & (f < hi)
    S[nm] = [np.corrcoef(PR[i, mm], PR[i0, mm])[0, 1] for i in range(len(PR))]
S.round(4).to_csv(os.path.join(HERE, "abn002_유사.csv"), index=False, encoding="utf-8-sig")
nor = S[(S.set == "train") & (S.y == 0)]

# %% 부딪힘 횟수 피처 기여도 (D_nimp · I_density, test)
thr = D["thr"]
C = pd.DataFrame([dict(file=fl["name"], label=fl["label"], prob=fl["prob"], D_nimp=fl["contrib"].get("D_nimp", 0.0),
                       I_density=fl["contrib"].get("I_density", 0.0), n_imp=round(float(np.exp(fl["vals"]["D_nimp"]))))
                  for fl in D["sets"]["test"]["files"]])
C["sum"] = C.D_nimp + C.I_density
C["prob_without"] = C.prob - C["sum"]
C["flip"] = ((C.prob >= thr) != (C.prob_without >= thr)).astype(int)
C.round(4).to_csv(os.path.join(HERE, "부딪힘횟수_기여.csv"), index=False, encoding="utf-8-sig")

# %% 요약
with open(os.path.join(HERE, "요약.txt"), "w", encoding="utf-8") as fo:
    fo.write(f"피처 {len(COLS)}열: {', '.join(COLS)}\nt-SNE KL {KL:.3f} · train끼리 최근접 거리 중앙 {D_TT:.2f}\n")
    fo.write(f"이름표 못 놓은 것: 그림1 {fail1} · 그림2 {fail2} · 그림3 {fail3}\n\n")
    fo.write("[이웃] test (확률 순)\n" + R[R.set == "test"].sort_values("prob", ascending=False).to_string(index=False) + "\n\n")
    fo.write("[이웃] val (확률 순)\n" + R[R.set == "val"].sort_values("prob", ascending=False).to_string(index=False) + "\n\n")
    fo.write("[abn_002형] train 정상 분위 50/95/100: " + " · ".join(f"{c} {nor[c].quantile(.5):.2f}/{nor[c].quantile(.95):.2f}/{nor[c].max():.2f}"
                                                                  for c in ["P83", "W83", "r_8k", "r_all", "max_over_bg"]) + "\n")
    cols_ = ["set", "file", "y", "P83", "W83", "F83", "K83", "max_over_bg", "r_8k", "r_all", "peak83"]
    fo.write("abn_002 행\n" + S.iloc[[i0]][cols_].round(3).to_string(index=False) + "\n")
    fo.write("8.3k 봉우리(P83 ≥ 0.75 · W83 ≥ 150 Hz) 켜진 파일\n" + S[S.peak83 == 1][cols_].round(3).to_string(index=False) + "\n")
    fo.write("val · test 8 kHz대 모양 상관 상위 8\n" + S[S.set != "train"].sort_values("r_8k", ascending=False).head(8)[cols_].round(3).to_string(index=False) + "\n")
    fo.write("val · test P83 상위 8\n" + S[S.set != "train"].sort_values("P83", ascending=False).head(8)[cols_].round(3).to_string(index=False) + "\n\n")
    fo.write(f"[부딪힘 횟수 기여] 문턱 {thr} · 판정이 바뀌는 파일 {int(C.flip.sum())}개\n" + C[(C.label == 1) | ((C.prob - thr).abs() < 0.06)].sort_values("prob").round(4).to_string(index=False) + "\n")
print("done")
