# %% [markdown]
# 발표 시각화 재료 — 최종 모델 10+2의 설계 결정을 데이터로 뒷받침하는 그림 (11-28)
# - 기준: 6_TEST_단계/최종·발표/발표_시각화_재료.md · 계획.md
# - 피처 = 팀 코드 모델_10p2.py 함수 그대로(tables → prep). 모델 코드 · 판정은 바꾸지 않는다
# - 그림 글자 = 자료/피처이름.csv 한국어 이름. 색 = 정상 파랑 · 고장 주황
# - 출력: 이 폴더 위의 A_데이터/ · B_전처리/ · … 에 png, 각 폴더에 수치.txt
#   conda run -n qe-phm python 6_TEST_단계/최종·발표/자료/run.py [단계 ...]   (단계 = A B C D …, 없으면 전부)
# %% 설정
import os
import sys

HERE = os.path.abspath(os.path.dirname(__file__) if "__file__" in dir() else ".")
ROOT = HERE
while not os.path.isdir(os.path.join(ROOT, "src")) and os.path.dirname(ROOT) != ROOT:
    ROOT = os.path.dirname(ROOT)
sys.path.insert(0, ROOT)
M10 = os.path.join(ROOT, "6_TEST_단계", "최종후보1_10p2", "자료")
sys.path.insert(0, os.path.join(M10, "7_코드"))
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal, stats
from sklearn.metrics import roc_auc_score

import 모델_10p2 as m10  # noqa: E402
from src import viz  # noqa: F401,E402  (한글 글꼴)

OUT = os.path.join(os.path.dirname(HERE), "공유")                # 6_TEST_단계/최종·발표/공유 (팀원에게 zip으로 보내는 폴더)
DATA = next(d for d in ("2_data", "data") if os.path.isdir(os.path.join(ROOT, d, "TeamProject_test")))
CACHE = os.path.join(ROOT, "4_outputs", "cache")
os.makedirs(CACHE, exist_ok=True)
NOR, ABN, VAL, TST, INK, MUTED = "#2a78d6", "#eb6834", "#8e6cc9", "#4a4a4a", "#333333", "#8a8a8a"
FS = m10.FS
STAGES = set(sys.argv[1:]) or set("ABMCDEFGHIJV")
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                     "axes.titlesize": 11, "axes.labelsize": 10, "figure.dpi": 110, "axes.unicode_minus": False})

NAME = pd.read_csv(os.path.join(HERE, "피처이름.csv"), encoding="utf-8").set_index("code")
VIEW = json.load(open(os.path.join(M10, "4_모델비교", "근거", "cv_10p2", "뷰어_데이터.json"), encoding="utf-8"))
USED = VIEW["used"]


def kname(c):
    return NAME.loc[c, "그림_이름"]


# 사용자 11-29: 발표에 쓰기엔 세세하거나 읽기 어려워 뺀 그림 · 폴더 (계산은 남기고 저장만 안 함)
DROP_FIGS = {"2-3_백색화전후.png", "7-2_H8_보정.png", "7-4_H3_대체관계.png", "8-2_상관히트맵.png",
             "8-3_선택과정_따라가기.png", "8-4_뽑힌횟수_최종vsCV.png", "10-3_파일x피처_기여지도.png", "B3-1_가장가까운train_거리.png"}
DROP_DIRS = {"B3_train범위_확인"}


def folder(name):
    top_ = "B_val_test" if name.startswith("B") else ("C_개념EDA" if name.startswith("C") else "A_train_EDA")   # A = train EDA, B = val · test 확정 근거, C = 개념 · 4집단 분포
    p = os.path.join(OUT, top_, name)
    os.makedirs(p, exist_ok=True)
    return p


def save(fig, fold, fname):
    if fname in DROP_FIGS or fold in DROP_DIRS:
        plt.close(fig)
        return
    from matplotlib.ticker import FuncFormatter, NullFormatter
    for a in fig.axes:                                        # log 축 눈금을 일반 숫자로 (위첨자 마이너스 글꼴 깨짐 피함)
        for ax_, sc in ((a.xaxis, a.get_xscale()), (a.yaxis, a.get_yscale())):
            if sc in ("log", "symlog"):
                ax_.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                ax_.set_minor_formatter(NullFormatter())
    fig.savefig(os.path.join(folder(fold), fname), dpi=150, bbox_inches="tight")
    plt.close(fig)


class Log:
    """폴더마다 수치.txt"""
    def __init__(self, fold):
        self.path = None if fold in DROP_DIRS else os.path.join(folder(fold), "수치.txt")
        self.lines = []

    def __call__(self, *a):
        self.lines.append(" ".join(str(x) for x in a))

    def write(self):
        if self.path is None:
            return
        open(self.path, "w", encoding="utf-8").write("\n".join(self.lines) + "\n")


# %% 데이터 · 피처 캐시 (train 150 + val 40 + test 40)
Xt, y, tn = m10.load_train(os.path.join(ROOT, DATA, "TeamProject_train_변경"))
Xv, vn = m10.load_folder(os.path.join(ROOT, DATA, "TeamProject_val", "val"))
Xs, sn = m10.load_folder(os.path.join(ROOT, DATA, "TeamProject_test", "test"))
nt, nv, ns = len(tn), len(vn), len(sn)
FEAT_CSV = os.path.join(CACHE, "발표_10p2_feat.csv")
if os.path.exists(FEAT_CSV):
    F = pd.read_csv(FEAT_CSV, encoding="utf-8-sig")
else:
    parts = [m10.tables(Xa, na) for Xa, na in ((Xt, tn), (Xv, vn), (Xs, sn))]
    X = pd.concat([p[0] for p in parts], ignore_index=True)
    AC = np.vstack([p[1] for p in parts])
    F = m10.prep(X, AC, np.r_[y, np.zeros(nv + ns, int)], np.arange(nt)).reset_index(drop=True)
    F.insert(0, "file", tn + vn + sn)
    F.insert(1, "set", ["train"] * nt + ["val"] * nv + ["test"] * ns)
    F.insert(2, "y", list(y) + [-1] * (nv + ns))
    F.to_csv(FEAT_CSV, index=False, encoding="utf-8-sig")
T = F[F.set == "train"].reset_index(drop=True)
assert list(T.file) == tn and (T.y.values == y).all()
AUC = {c: roc_auc_score(y, T[c]) for c in USED}
for c in USED:                                                # 기록(뷰어_데이터.json)과 같은 값인가
    assert abs(AUC[c] - VIEW["aucs"][c]) < 0.002, (c, AUC[c], VIEW["aucs"][c])
SIG = {n: x for n, x in zip(tn + vn + sn, np.vstack([Xt, Xv, Xs]))}


def pick(col, lab, q=0.5):
    """train 라벨 lab 중 col 값이 그 라벨의 q 분위에 가장 가까운 파일 (대표 파일 고르기, 손으로 고르지 않음)"""
    s = T[T.y == lab].set_index("file")[col]
    return (s - s.quantile(q)).abs().idxmin()


REP_N, REP_A = pick("A_segk", 0), pick("A_segk", 1)          # 대표 정상 · 대표 고장 = 구간 첨도 중앙값에 가장 가까운 파일


def hp10(x):
    return signal.sosfiltfilt(m10.SOS["hp10"], x - x.mean())


def whiten_parts(x):
    """모델_10p2.features와 같은 순서: 평균 제거 → 10 Hz 고역 → AR(40) 백색화 → 8σ 봉우리. 반환 (xs, w, sig, pk) — xs와 w는 같은 시간축"""
    xh = hp10(x)
    w = m10.ar_whiten(xh)[m10.TR:-m10.TR]
    xs = xh[m10.TR + m10.P: m10.TR + m10.P + len(w)]           # w[i] ↔ xh[i + P + TR]
    sig = np.median(np.abs(w)) / 0.6745
    pk, _ = signal.find_peaks(np.abs(w), height=8 * sig, distance=250)
    return xs, w, sig, pk


def strip(ax, col, title=None, ylab=None, transform=None, show_auc=True):
    """정상 · 고장 점 분포 + 중앙값 가로선 (발표 초안 12쪽과 같은 형식)"""
    rng = np.random.default_rng(0)
    for k, (lab, color, nm) in enumerate(((0, NOR, "정상 120"), (1, ABN, "고장 30"))):
        v = T.loc[T.y == lab, col].values.astype(float)
        if transform is not None:
            v = transform(v)
        ax.scatter(k + rng.uniform(-.18, .18, len(v)), v, s=14, color=color, alpha=.75, lw=0)
        ax.hlines(np.median(v), k - .26, k + .26, color="#1f2d4d", lw=2)
    ax.set_xticks([0, 1], ["정상 120", "고장 30"])
    ax.set_xlim(-.6, 1.6)
    ax.set_title(title or kname(col), fontsize=10.5)
    if ylab:
        ax.set_ylabel(ylab)
    if show_auc:
        ax.text(.02, .97, f"AUC {AUC.get(col, roc_auc_score(y, T[col])):.3f}", transform=ax.transAxes, va="top", fontsize=8.5, color=MUTED)
    ax.grid(axis="y", alpha=.25)


# %% A 데이터: 크기가 아니라 형태
if "A" in STAGES:
    L = Log("01_데이터")
    # A1 RMS 관리도: 파일마다 RMS(평균 제거), 정상 120으로 중심선 · 3σ 관리한계
    rms = np.array([np.sqrt(((SIG[n] - SIG[n].mean()) ** 2).mean()) for n in tn])
    mu, sd = rms[y == 0].mean(), rms[y == 0].std(ddof=1)
    ucl = mu + 3 * sd
    over_a, over_n = int((rms[y == 1] > ucl).sum()), int((rms[y == 0] > ucl).sum())
    tp, fn, fp = over_a, 30 - over_a, over_n
    f2 = 5 * tp / (5 * tp + 4 * fn + fp) if tp else 0.0
    fig, ax = plt.subplots(figsize=(11, 4.2))
    idx = np.arange(nt)
    ax.scatter(idx[y == 0], rms[y == 0], s=16, color=NOR, label="정상", zorder=3)
    ax.scatter(idx[y == 1], rms[y == 1], s=22, color=ABN, label="고장", zorder=3)
    ax.axhline(mu, color=MUTED, lw=1)
    ax.axhline(ucl, color="#c0392b", lw=1.4, ls="--")
    ax.text(nt + 1, ucl, f" 관리한계 {ucl:.3f} g\n (정상 평균 + 3σ)", va="center", fontsize=8.5, color="#c0392b")
    ax.text(nt + 1, mu, f" 중심선 {mu:.3f} g", va="center", fontsize=8.5, color=MUTED)
    ax.set_xlabel("파일 (정상 120 → 고장 30)")
    ax.set_ylabel("RMS (g)")
    ax.set_title(f"진동 크기(RMS)로는 고장을 거의 못 가른다 — 관리한계를 넘는 고장 {over_a}/30 · 정상 {over_n}/120 → F2 {f2:.3f}")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    save(fig, "01_데이터", "1-1_RMS관리도.png")
    L(f"A1 RMS 관리도: 중심 {mu:.4f} g · 3σ 한계 {ucl:.4f} g · 넘는 고장 {over_a}/30 · 정상 {over_n}/120 · F2 {f2:.3f}")
    L(f"   고장 RMS 중앙 {np.median(rms[y == 1]):.4f} · 정상 중앙 {np.median(rms[y == 0]):.4f} · RMS 단변량 AUC {roc_auc_score(y, rms):.3f}")

    # A2 대표 파형 한 쌍 (10 Hz 고역, 같은 세로축) + 가장 큰 순간 20 ms 확대
    xs_n, xs_a = hp10(SIG[REP_N]), hp10(SIG[REP_A])
    lim = 1.05 * max(np.abs(xs_n).max(), np.abs(xs_a).max())
    tt = np.arange(len(xs_n)) / FS
    fig, axs = plt.subplots(2, 2, figsize=(12, 5.4), gridspec_kw=dict(width_ratios=[3.2, 1]))
    for r, (nm, xs, color, lab) in enumerate(((REP_N, xs_n, NOR, "정상"), (REP_A, xs_a, ABN, "고장"))):
        k = int(np.abs(xs).argmax())
        axs[r, 0].plot(tt, xs, color=color, lw=.5)
        axs[r, 0].set_ylim(-lim, lim)
        axs[r, 0].set_ylabel("가속도 (g)")
        axs[r, 0].set_title(f"{lab} {nm} — RMS {np.sqrt((xs ** 2).mean()):.3f} g · 구간 첨도 {np.exp(T.set_index('file').loc[nm, 'A_segk']):.1f}", fontsize=10)
        axs[r, 0].axvspan(tt[max(k - 250, 0)], tt[min(k + 250, len(tt) - 1)], color="#f5c518", alpha=.35)
        sl = slice(max(k - 250, 0), k + 250)
        axs[r, 1].plot((np.arange(len(xs))[sl] - k) / FS * 1000, xs[sl], color=color, lw=.8)
        axs[r, 1].set_title("가장 큰 순간 ±10 ms", fontsize=9.5)
        axs[r, 1].set_xlabel("ms")
    axs[1, 0].set_xlabel("시간 (s)")
    fig.suptitle("크기는 비슷해도 모양이 다르다: 고장은 짧고 뾰족한 타격이 반복된다 (대표 파일 = 구간 첨도가 각 집단 중앙값에 가장 가까운 파일)",
                 x=.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, "01_데이터", "1-2_대표파형_정상고장.png")
    L(f"A2 대표 파일: 정상 {REP_N} · 고장 {REP_A} (A_segk 중앙값에 가장 가까운 파일)")
    L.write()

# %% B 전처리: 평균 제거 → 10 Hz 고역 → AR(40) 백색화 → 8σ 충격
if "B" in STAGES:
    L = Log("02_전처리")
    x = SIG[REP_A]
    tt = np.arange(len(x)) / FS
    xm = x - x.mean()
    xh = hp10(x)
    xs, w, sig, pk = whiten_parts(x)
    tw = (np.arange(len(w)) + m10.TR + m10.P) / FS
    # B1 단계별 파형
    fig, axs = plt.subplots(4, 1, figsize=(12, 8.4), sharex=True)
    axs[0].plot(tt, x, color=INK, lw=.5); axs[0].axhline(x.mean(), color="#c0392b", lw=1, ls="--")
    axs[0].set_title(f"① 원신호 — 평균 {x.mean():+.3f} g (센서 오프셋: 정보가 아니라 측정 조건)", fontsize=10)
    axs[1].plot(tt, xm, color=INK, lw=.5); axs[1].set_title("② 평균 제거 — 느린 흔들림(하중 변화)이 아직 섞여 있음", fontsize=10)
    axs[2].plot(tt, xh, color=ABN, lw=.5); axs[2].set_title("③ 10 Hz 고역통과 — 하중에 따른 느린 흔들림 제거, 타격 · 울림만 남음 (울림 · 첨도 피처의 입력)", fontsize=10)
    axs[3].plot(tw, w / sig, color="#1f2d4d", lw=.5)
    axs[3].axhline(8, color="#c0392b", lw=1, ls="--"); axs[3].axhline(-8, color="#c0392b", lw=1, ls="--")
    axs[3].plot(tw[pk], np.abs(w[pk]) / sig * np.sign(w[pk]), "v", color="#c0392b", ms=6)
    axs[3].set_title(f"④ AR(40) 백색화 ÷ 바탕 σ — 예측 가능한 울림을 지우고 '새로 들어온 충격'만 남김, ±8σ를 넘는 봉우리 = 충격 {len(pk)}개", fontsize=10)
    axs[3].set_xlabel("시간 (s)")
    for a in axs[:3]:
        a.set_ylabel("g")
    axs[3].set_ylabel("σ 배수")
    fig.suptitle(f"전처리 단계 — 고장 {REP_A}", x=.01, ha="left", fontsize=11.5)
    fig.tight_layout()
    save(fig, "02_전처리", "2-1_전처리단계.png")

    # B2 저주파: 10 Hz 아래 에너지가 전체에서 차지하는 몫 (평균 제거 신호), 정상 · 고장
    def low_share(v, f_hi=10):
        f, P = signal.welch(v - v.mean(), FS, nperseg=2 ** 15)
        return P[(f > 0) & (f < f_hi)].sum() / P[f > 0].sum()
    share = np.array([low_share(SIG[n]) for n in tn])
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw=dict(width_ratios=[2, 1]))
    for n, color, lab in ((REP_N, NOR, f"정상 {REP_N}"), (REP_A, ABN, f"고장 {REP_A}")):
        f, P = signal.welch(SIG[n] - SIG[n].mean(), FS, nperseg=2 ** 15)
        m = (f > 0) & (f <= 200)
        axs[0].semilogy(f[m], P[m], color=color, lw=1.2, label=lab)
    axs[0].axvspan(0, 10, color="#f5c518", alpha=.35)
    axs[0].text(10.5, axs[0].get_ylim()[1], " 10 Hz 고역통과가 지우는 곳", va="top", fontsize=8.5)
    axs[0].set_xlabel("주파수 (Hz)"); axs[0].set_ylabel("PSD (g²/Hz)")
    axs[0].set_title("0–200 Hz 스펙트럼 (평균만 뺀 신호)", fontsize=10)
    axs[0].legend(fontsize=8.5, frameon=False)
    rng = np.random.default_rng(0)
    for k, (lab, color) in enumerate(((0, NOR), (1, ABN))):
        v = share[y == lab] * 100
        axs[1].scatter(k + rng.uniform(-.18, .18, len(v)), v, s=12, color=color, alpha=.75, lw=0)
        axs[1].hlines(np.median(v), k - .26, k + .26, color="#1f2d4d", lw=2)
    axs[1].set_xticks([0, 1], ["정상 120", "고장 30"]); axs[1].set_ylabel("10 Hz 아래 에너지 몫 (%)")
    axs[1].set_title(f"10 Hz 아래 몫 — AUC {roc_auc_score(y, share):.3f}", fontsize=10)
    fig.suptitle("느린 흔들림은 정상 · 고장을 가르지 않는다 → 10 Hz 고역통과로 지우고 타격 · 울림만 본다", x=.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, "02_전처리", "2-2_저주파_10Hz.png")
    L(f"B2 10 Hz 아래 에너지 몫: 정상 중앙 {np.median(share[y == 0]) * 100:.2f} % · 고장 중앙 {np.median(share[y == 1]) * 100:.2f} % · AUC {roc_auc_score(y, share):.3f}")

    # B3 백색화 전후 확대: 가장 큰 충격 ±15 ms
    k = pk[np.argmax(np.abs(w[pk]))]
    sl = slice(max(k - 375, 0), k + 375)
    ms = (np.arange(len(w))[sl] - k) / FS * 1000
    fig, axs = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True)
    axs[0].plot(ms, xs[sl], color=ABN, lw=.9); axs[0].set_ylabel("g")
    axs[0].set_title("10 Hz 고역 신호: 충격 뒤로 구조물이 수 ms 동안 운다(울림)", fontsize=10)
    axs[1].plot(ms, w[sl] / sig, color="#1f2d4d", lw=.9); axs[1].axhline(8, color="#c0392b", ls="--", lw=1); axs[1].axhline(-8, color="#c0392b", ls="--", lw=1)
    axs[1].set_title("AR(40) 백색화: 울림(앞 40점으로 예측되는 부분)이 지워지고 충격 시점만 뾰족하게 남는다", fontsize=10)
    axs[1].set_ylabel("σ 배수"); axs[1].set_xlabel("가장 큰 충격 기준 시간 (ms)")
    fig.suptitle(f"백색화 전후 — {REP_A}", x=.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, "02_전처리", "2-3_백색화전후.png")

    # B4 8σ 충격 검출: 대표 정상 vs 대표 고장
    fig, axs = plt.subplots(2, 1, figsize=(12, 5.6), sharex=True, sharey=True)
    for a, n, color, lab in ((axs[0], REP_N, NOR, "정상"), (axs[1], REP_A, ABN, "고장")):
        xs_, w_, s_, pk_ = whiten_parts(SIG[n])
        tw_ = (np.arange(len(w_)) + m10.TR + m10.P) / FS
        a.plot(tw_, np.abs(w_) / s_, color=color, lw=.5)
        a.axhline(8, color="#c0392b", lw=1.2, ls="--")
        a.plot(tw_[pk_], np.abs(w_[pk_]) / s_, "v", color="#c0392b", ms=6)
        a.set_title(f"{lab} {n} — 충격 {len(pk_)}개", fontsize=10)
        a.set_ylabel("|백색화| ÷ 바탕 σ")
    axs[1].set_xlabel("시간 (s)")
    fig.suptitle("충격 정의 = 백색화 신호가 바탕(MAD σ)의 8배를 넘는 봉우리 (10 ms 간격) → 충격 수 · 울림 피처의 출발점", x=.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, "02_전처리", "2-4_8시그마충격검출.png")
    nimp = np.exp(T.D_nimp.values).round().astype(int)
    L(f"B4 충격 수(8σ): 정상 중앙 {np.median(nimp[y == 0]):.0f} · 고장 중앙 {np.median(nimp[y == 1]):.0f} · 충격 0개 파일 정상 {(nimp[y == 0] == 0).sum()} · 고장 {(nimp[y == 1] == 0).sum()}")
    L(f"   대표 파일 충격 수: 정상 {REP_N} {len(whiten_parts(SIG[REP_N])[3])} · 고장 {REP_A} {len(pk)}")
    L.write()

# %% M 신호 보기 방법: 첨도 · 스펙트로그램 · PSD · 충격 포락선과 울림 창
if "M" in STAGES:
    L = Log("03_신호보기_방법")
    # 3-1 첨도란: 0.1 s 구간의 값 분포. 조용한 구간(정상) vs 타격 구간(고장)
    def seg_of(n, which):
        xs = hp10(SIG[n])[m10.TR:-m10.TR]
        segs = xs[:len(xs) // 2500 * 2500].reshape(-1, 2500)
        k = stats.kurtosis(segs, axis=1, fisher=False)
        i = int(np.argsort(k)[len(k) // 2]) if which == "median" else int(k.argmax())
        return segs[i], k[i]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4), gridspec_kw=dict(width_ratios=[1.2, 1.2, 1.4]))
    sn_, kn_ = seg_of(REP_N, "median")
    sa_, ka_ = seg_of(REP_A, "max")
    for a, s_, k_, color, lab in ((axs[0], sn_, kn_, NOR, f"정상 {REP_N}: 보통 구간"), (axs[1], sa_, ka_, ABN, f"고장 {REP_A}: 타격 구간")):
        a.plot(np.arange(len(s_)) / FS * 1000, s_ / s_.std(), color=color, lw=.6)
        a.set_title(f"{lab} — 첨도 {k_:.1f}", fontsize=10)
        a.set_xlabel("ms (0.1 s 구간)"); a.set_ylabel("값 ÷ 표준편차")
        a.set_ylim(-12, 12)
    bins = np.linspace(-12, 12, 81)
    for s_, color, lab in ((sn_, NOR, f"정상 (첨도 {kn_:.1f})"), (sa_, ABN, f"고장 (첨도 {ka_:.1f})")):
        axs[2].hist(s_ / s_.std(), bins=bins, density=True, histtype="step", color=color, lw=1.6, label=lab)
    g = np.linspace(-12, 12, 400)
    axs[2].plot(g, stats.norm.pdf(g), color=MUTED, ls=":", lw=1.4, label="정규 분포 (첨도 3)")
    axs[2].set_yscale("log"); axs[2].set_ylim(1e-4, 1)
    axs[2].set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1], ["0.0001", "0.001", "0.01", "0.1", "1"])   # 위첨자 마이너스 글꼴 깨짐 피함
    axs[2].minorticks_off()
    axs[2].set_title("값 분포 (세로 log): 타격이 섞이면 꼬리가 두꺼워진다", fontsize=10)
    axs[2].set_xlabel("값 ÷ 표준편차"); axs[2].legend(fontsize=8.5, frameon=False)
    fig.suptitle("첨도 K = E[(x - μ)⁴] / σ⁴ —진동 크기가 아니라 '가끔 크게 튀는가'를 잰다", x=.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, "03_신호보기_방법", "3-1_첨도란.png")
    L(f"3-1 첨도: 정상 {REP_N} 중앙 구간 {kn_:.2f} · 고장 {REP_A} 최대 구간 {ka_:.2f}")

    # 3-2 스펙트로그램: 언제 어느 주파수로 울렸나
    # 두 열(정상 | 고장) × [파형 띠 + 스펙트로그램], 같은 색 범위, 512점 창(20 ms) · 87.5 % 겹침, 오른쪽에 대역 괄호
    specs = {}
    for n in (REP_N, REP_A):
        f, t, Sx = signal.spectrogram(hp10(SIG[n]), FS, window="hann", nperseg=512, noverlap=448)
        specs[n] = (f, t, 10 * np.log10(Sx + 1e-20))
    allv = np.concatenate([v[2].ravel() for v in specs.values()])
    vmin, vmax = np.percentile(allv, 20), np.percentile(allv, 99.95)
    fig = plt.figure(figsize=(15, 6.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 4.2], width_ratios=[1, 1, .16, .035], hspace=.06, wspace=.06)
    for j, (n, color, lab) in enumerate(((REP_N, NOR, "정상"), (REP_A, ABN, "고장"))):
        f, t, S = specs[n]
        xw = hp10(SIG[n])
        aw = fig.add_subplot(gs[0, j])
        aw.plot(np.arange(len(xw)) / FS, xw, color=color, lw=.45)
        aw.set_xlim(t[0], t[-1]); aw.set_xticks([]); aw.set_yticks([])
        for s_ in aw.spines.values():
            s_.set_visible(False)
        aw.set_title(f"{lab} {n}", fontsize=11, color=color, weight="bold")
        a = fig.add_subplot(gs[1, j])
        im = a.pcolormesh(t, f / 1000, S, shading="gouraud", cmap="inferno", vmin=vmin, vmax=vmax, rasterized=True)
        a.set_ylim(0, 12.5); a.set_xlim(t[0], t[-1])
        a.set_xlabel("시간 (s)")
        if j == 0:
            a.set_ylabel("주파수 (kHz)")
        else:
            a.set_yticklabels([])
        for lo, hi, txt, c_ in ((2, 4, "연결부\n2–4 kHz", "#7fd3ff"), (6.5, 7.5, "본체 모드\n6.5–7.5 kHz", "#d9f0a3")):
            a.plot([t[-1] * 1.004] * 2, [lo, hi], color=c_, lw=3, clip_on=False, solid_capstyle="butt")
            if j == 1:
                a.text(t[-1] * 1.012, (lo + hi) / 2, txt, va="center", fontsize=8.5, color="#333", clip_on=False)
        for s_ in a.spines.values():
            s_.set_visible(False)
    cax = fig.add_subplot(gs[1, 3])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("파워 (dB)")
    cb.outline.set_visible(False)
    fig.suptitle("스펙트로그램 — 정상은 가끔 한 번 본체 모드(약 7 kHz)로 울고, 고장은 타격이 반복되며 2–4 kHz(연결부)까지 운다",
                 x=.01, ha="left", fontsize=11.5, y=.99)
    save(fig, "03_신호보기_방법", "3-2_스펙트로그램_정상고장.png")

    # 3-3 PSD: train 정상 120의 5–95 % 띠 · 중앙, 고장 30 중앙
    f, P = signal.welch(np.vstack([hp10(SIG[n]) for n in tn]), FS, nperseg=4096)
    LP = np.log10(P + 1e-20)
    fig, ax = plt.subplots(figsize=(12, 4.6))
    fk = f / 1000
    ax.fill_between(fk, *np.percentile(LP[y == 0], [5, 95], 0), color=NOR, alpha=.18, lw=0, label="정상 5–95 %")
    ax.plot(fk, np.median(LP[y == 0], 0), color=NOR, lw=1.4, label="정상 중앙")
    ax.plot(fk, np.median(LP[y == 1], 0), color=ABN, lw=1.4, label="고장 중앙")
    ax.axvspan(2, 4, color="#f5c518", alpha=.25, lw=0)
    ax.text(3, ax.get_ylim()[1], "2–4 kHz", ha="center", va="top", fontsize=9)
    ax.set_xlabel("주파수 (kHz)"); ax.set_ylabel("log₁₀ PSD (g²/Hz)")
    ax.set_xlim(0, 12.5); ax.legend(fontsize=9, frameon=False, loc="upper right")
    ax.set_title("평균 스펙트럼(Welch, 10 Hz 고역): 고장은 2–4 kHz가 정상 띠 위로 올라온다 — 2초 전체 평균이라 짧은 타격은 묻힌다", fontsize=10.5)
    save(fig, "03_신호보기_방법", "3-3_PSD_정상띠_고장중앙.png")
    b = (f >= 2000) & (f < 4000)
    L(f"3-3 PSD 2–4 kHz 평균 log10: 정상 중앙 {np.median(LP[y == 0][:, b].mean(1)):.2f} · 고장 중앙 {np.median(LP[y == 1][:, b].mean(1)):.2f}")

    # 3-4 충격 하나 해부: 파형 + 포락선 + 울림 창(H8 8 ms · 큰 충격 피처 12 ms) + 창의 스펙트럼 → 울림 주파수
    xs, w, sig_, pk = whiten_parts(SIG[REP_A])
    k = pk[np.argmax(np.abs(w[pk]))]
    sl = slice(k - 125, k + 625)
    ms = (np.arange(len(xs))[sl] - k) / FS * 1000
    env = np.abs(signal.hilbert(xs))
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw=dict(width_ratios=[1.6, 1]))
    axs[0].plot(ms, xs[sl], color=ABN, lw=.8, label="파형 (10 Hz 고역)")
    axs[0].plot(ms, env[sl], color="#1f2d4d", lw=1.2, label="포락선 |Hilbert|")
    axs[0].axvspan(0, 8, color="#f5c518", alpha=.35, label="8 ms 창 (H8: 모든 충격)")
    r0 = -m10.P / FS * 1000                                       # 팀 코드: 큰 충격 창은 백색화 지연(40점)을 보정하지 않고 자른다 → −1.6 ms부터
    axs[0].axvspan(r0, r0 + 12, color="#f5c518", alpha=.15, label="12 ms 창 (울림 비율 · 에너지비: 큰 충격 20개, −1.6 ms부터)")
    axs[0].set_xlabel("충격 기준 시간 (ms)"); axs[0].set_ylabel("g")
    axs[0].legend(fontsize=8, frameon=False, loc="upper right")
    axs[0].set_title("충격 → 수 ms 동안 감쇠하며 울림 (포락선이 지수적으로 줄어듦)", fontsize=10)
    fr = np.fft.rfftfreq(1024, 1 / FS)
    for L_, color, lab in ((200, ABN, "8 ms 창"), (300, "#1f2d4d", "12 ms 창")):
        seg = xs[k:k + L_] if L_ == 200 else xs[k - m10.P:k - m10.P + L_]   # xs는 w와 같은 시간축(지연 보정됨). H8 = 보정 위치, 큰 충격 창 = 보정 없음
        Sp = np.abs(np.fft.rfft(seg * np.hanning(L_), 1024)) ** 2
        m = (fr >= 1000) & (fr < 12000)
        axs[1].plot(fr / 1000, Sp / Sp[m].max(), color=color, lw=1.2, label=f"{lab}: 최대 {fr[m][Sp[m].argmax()] / 1000:.2f} kHz")
    axs[1].axvspan(2, 4, color="#f5c518", alpha=.25, lw=0)
    axs[1].set_xlim(0, 12.5); axs[1].set_xlabel("주파수 (kHz)"); axs[1].set_ylabel("상대 파워")
    axs[1].legend(fontsize=8.5, frameon=False)
    axs[1].set_title("창의 스펙트럼 → 가장 센 주파수 = 이 충격의 울림 주파수", fontsize=10)
    fig.suptitle(f"충격 하나 해부 — {REP_A}의 가장 큰 충격. 울림 주파수를 충격마다 모아 비율로 만든 것이 울림 피처다", x=.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, "03_신호보기_방법", "3-4_충격해부_포락선_울림창.png")
    L.write()

# %% C 충격 뾰족함: 첨도 6종
if "C" in STAGES:
    L = Log("04_충격_뾰족함")
    # C1 구간 첨도 개념: 2초를 0.1 s × 20 구간, 구간마다 첨도
    fig, axs = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for a, n, color, lab in ((axs[0], REP_N, NOR, "정상"), (axs[1], REP_A, ABN, "고장")):
        xs = hp10(SIG[n])[m10.TR:-m10.TR]
        Lseg = 2500
        segs = xs[:len(xs) // Lseg * Lseg].reshape(-1, Lseg)
        kseg = stats.kurtosis(segs, axis=1, fisher=False)
        t0 = np.arange(len(xs)) / FS
        a.plot(t0, xs / np.abs(xs).max(), color=color, lw=.4, alpha=.8)
        a2 = a.twinx()
        a2.bar((np.arange(len(kseg)) + .5) * Lseg / FS, kseg, width=Lseg / FS * .85, color="#1f2d4d", alpha=.25)
        a2.axhline(3, color=MUTED, lw=1, ls=":")
        a2.set_ylabel("구간 첨도", color="#1f2d4d")
        a2.set_ylim(0, max(12, kseg.max() * 1.1))
        a2.spines["right"].set_visible(True)
        a.set_yticks([])
        a.set_title(f"{lab} {n} — 구간 첨도 평균 {kseg.mean():.1f} (점선 3 = 정규 잡음)", fontsize=10)
    axs[1].set_xlabel("시간 (s)")
    fig.suptitle("구간 첨도: 2초를 0.1초 × 20구간으로 나눠 구간마다 첨도 → 평균. 짧은 타격이 여러 구간에서 반복되면 커진다", x=.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, "04_충격_뾰족함", "4-1_구간첨도_개념.png")

    # C2 6종 분포
    cols = ["A_segk", "b25_5_segk", "D_segk", "A_kurt", "b25_5_kurt", "SK_200_3k"]
    fig, axs = plt.subplots(1, 6, figsize=(15, 4))
    for a, c in zip(axs, cols):
        strip(a, c, ylab="값 (log)" if c != "SK_200_3k" else "값 (log 축)")
        if c == "SK_200_3k":
            a.set_yscale("log")
    fig.suptitle("충격 뾰족함 피처 6종 — 고장은 모두 정상보다 크다 (가로선 = 중앙값, AUC = 단변량 분리도, train 150)", x=.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, "04_충격_뾰족함", "4-2_뾰족함_6종_분포.png")
    for c in cols:
        L(f"{c} ({kname(c)}): AUC {AUC[c]:.3f} · 최종 모델 뽑힘 {VIEW['sel_final'].get(c, 0)}/10")
    L.write()

# %% D 충격 횟수: 충격 수 · 충격 시간 비율
if "D" in STAGES:
    L = Log("05_충격_횟수")
    fig, axs = plt.subplots(2, 1, figsize=(12, 5.8), sharex=True)
    for a, n, color, lab in ((axs[0], REP_N, NOR, "정상"), (axs[1], REP_A, ABN, "고장")):
        xs = hp10(SIG[n])[m10.TR:-m10.TR]
        env = np.abs(signal.hilbert(xs))
        thr = np.median(env) * 6
        on = np.convolve(env > thr, np.ones(250), "same") > 0
        t0 = np.arange(len(xs)) / FS
        a.plot(t0, env, color=color, lw=.5)
        a.axhline(thr, color="#c0392b", lw=1.2, ls="--")
        a.fill_between(t0, 0, env.max(), where=on, color="#f5c518", alpha=.35, lw=0)
        a.set_title(f"{lab} {n} — 충격 시간 비율 {on.mean() * 100:.1f} % (노란 띠 = 포락선이 중앙값의 6배를 넘은 순간 ±5 ms)", fontsize=10)
        a.set_ylabel("포락선 (g)")
    axs[1].set_xlabel("시간 (s)")
    fig.suptitle("충격 시간 비율: 진폭 포락선이 바탕의 6배를 넘는 순간 주변이 2초 중 얼마나 되나", x=.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, "05_충격_횟수", "5-1_충격시간비율_개념.png")

    fig, axs = plt.subplots(1, 2, figsize=(8, 4))
    strip(axs[0], "D_nimp", ylab="충격 수 (개)", transform=lambda v: np.exp(v))
    axs[0].set_yscale("log")
    strip(axs[1], "I_density", ylab="충격 시간 비율 (%)", transform=lambda v: np.exp(v) * 100)
    axs[1].set_yscale("log")
    fig.suptitle("충격 횟수 피처 — 고장은 타격이 더 자주, 더 오래 (세로축 log)", x=.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, "05_충격_횟수", "5-2_횟수_2종_분포.png")
    for c in ("D_nimp", "I_density"):
        v = np.exp(T[c].values)
        L(f"{c} ({kname(c)}): AUC {AUC[c]:.3f} · 정상 중앙 {np.median(v[y == 0]):.4g} · 고장 중앙 {np.median(v[y == 1]):.4g} · 최종 모델 뽑힘 {VIEW['sel_final'].get(c, 0)}/10")
    L.write()
# %% 공통: 충격마다 울림 주파수 (H8과 같은 정의: 백색화 8σ 충격, 지연 보정 위치부터 8 ms, 1–12 kHz 최대)
def ring_freqs(n):
    xs, w, s_, pk = whiten_parts(SIG[n])
    fr = np.fft.rfftfreq(1024, 1 / FS)
    m = (fr >= 1000) & (fr < 12000)
    out = []
    for k in pk:
        seg = xs[k:k + m10.H8_WIN]
        if len(seg) < m10.H8_WIN:
            continue
        Sp = np.abs(np.fft.rfft(seg * np.hanning(m10.H8_WIN), 1024)) ** 2
        out.append(fr[m][Sp[m].argmax()] / 1000)
    return np.array(out)


if STAGES & set("EF"):
    RF = {n: ring_freqs(n) for n in tn}
    Tf = T.set_index("file")
    for n in tn:                                              # 모델_10p2.features의 H8 원재료(k, n)와 같은가
        assert len(RF[n]) == int(Tf.loc[n, "_h8n"]) and int(((RF[n] >= 2) & (RF[n] < 4)).sum()) == int(Tf.loc[n, "_h8k"]), n

# %% E 울림: 어느 주파수로 우나
if "E" in STAGES:
    L = Log("06_울림")
    # 6-1 충격마다 울림 주파수 분포 (정상 · 고장 각각 모든 충격을 모음)
    pool = {lab: np.concatenate([RF[n] for n, yy in zip(tn, y) if yy == lab]) for lab in (0, 1)}
    bins = np.arange(1, 12.01, .25)
    fig, ax = plt.subplots(figsize=(12, 4.4))
    for lab, color, nm in ((0, NOR, "정상"), (1, ABN, "고장")):
        ax.hist(pool[lab], bins=bins, density=True, color=color, alpha=.45 if lab == 0 else .55, label=f"{nm} 충격 {len(pool[lab])}개")
    ax.axvspan(2, 4, color="#f5c518", alpha=.2, lw=0)
    ax.text(3, ax.get_ylim()[1] * .97, "2–4 kHz\n연결부", ha="center", va="top", fontsize=9)
    ax.axvspan(5, 8, color=NOR, alpha=.06, lw=0)
    ax.text(6.5, ax.get_ylim()[1] * .97, "5–8 kHz\n본체 모드", ha="center", va="top", fontsize=9)
    ax.set_xlabel("충격 직후 8 ms의 가장 센 주파수 (kHz)"); ax.set_ylabel("밀도")
    ax.legend(fontsize=9, frameon=False, loc="upper right")
    f24 = {lab: ((pool[lab] >= 2) & (pool[lab] < 4)).mean() for lab in (0, 1)}
    f58 = {lab: ((pool[lab] >= 5) & (pool[lab] < 8)).mean() for lab in (0, 1)}
    ax.set_title(f"충격이 어느 주파수로 우나 — 2–4 kHz로 우는 충격: 정상 {f24[0] * 100:.0f} % · 고장 {f24[1] * 100:.0f} %, 5–8 kHz: 정상 {f58[0] * 100:.0f} % · 고장 {f58[1] * 100:.0f} %", fontsize=10.5)
    save(fig, "06_울림", "6-1_충격울림주파수_분포.png")
    L(f"6-1 충격 수: 정상 {len(pool[0])} · 고장 {len(pool[1])} · 2–4 kHz 비율 정상 {f24[0]:.3f} · 고장 {f24[1]:.3f} · 5–8 kHz 정상 {f58[0]:.3f} · 고장 {f58[1]:.3f}")

    # 6-2 울림 · 대역 피처 5종 분포
    cols = ["R_frac_2_5k", "R_ring_25_58", "R_ring_811_58", "R_811_over_25", "AR_resid"]
    fig, axs = plt.subplots(1, 5, figsize=(14, 4))
    for a, c in zip(axs, cols):
        strip(a, c, ylab="값" if c == "R_frac_2_5k" else "값 (log)")
    fig.suptitle("울림 · 대역 피처 — 고장은 연결부(2–5 kHz) · 고차(8–11 kHz)로 더 울고, 정상 AR 예측기로 설명이 안 된다", x=.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, "06_울림", "6-2_울림피처_5종_분포.png")
    for c in cols:
        L(f"{c} ({kname(c)}): AUC {AUC[c]:.3f} · 최종 모델 뽑힘 {VIEW['sel_final'].get(c, 0)}/10")
    L.write()

# %% F H8 · H13 고정: 2–4 kHz 울림을 항상 보게 한다
if "F" in STAGES:
    L = Log("07_H8H13_고정")
    S32 = json.load(open(os.path.join(M10, "4_모델비교", "근거", "cv_32vs35", "summary.json"), encoding="utf-8"))
    SP2 = json.load(open(os.path.join(M10, "4_모델비교", "근거", "cv_10p2", "summary.json"), encoding="utf-8"))
    # 7-1 두 피처 분포
    fig, axs = plt.subplots(1, 2, figsize=(8.5, 4.2))
    strip(axs[0], "H8_ring_2-4k", ylab="비율 (보정 후)")
    strip(axs[1], "H13_share_2-4k", ylab="log₁₀ 몫")
    fig.suptitle("연결부 대역 피처 H8 · H13 — 고장 쪽이 높다", x=.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, "07_H8H13_고정", "7-1_H8H13_분포.png")
    # 7-2 H8 보정: 충격 수 n이 적은 파일은 정상 비율 p0 쪽으로 당겨진다
    n_ = T["_h8n"].values.astype(float); k_ = T["_h8k"].values.astype(float)
    raw = np.where(n_ > 0, k_ / np.maximum(n_, 1), np.nan)
    p0 = k_[y == 0].sum() / n_[y == 0].sum()
    shr = T["H8_ring_2-4k"].values
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
    for lab, color, nm in ((0, NOR, "정상"), (1, ABN, "고장")):
        mm = y == lab
        axs[0].scatter(n_[mm], raw[mm], s=18, color=color, alpha=.35, lw=0)
        axs[0].scatter(n_[mm], shr[mm], s=22, color=color, label=f"{nm}", lw=0)
    axs[0].axhline(p0, color=MUTED, ls=":", lw=1.2)
    axs[0].text(axs[0].get_xlim()[1], p0, f" p0 = {p0:.3f}\n (학습 정상 합동 비율)", va="center", fontsize=8.5, color=MUTED)
    axs[0].set_xscale("symlog", linthresh=5); axs[0].set_xlabel("충격 수 n"); axs[0].set_ylabel("2–4 kHz 울림 비율")
    axs[0].set_title("연한 점 = 그냥 비율 k/n, 진한 점 = 보정 (k + 5·p0)/(n + 5)", fontsize=10)
    axs[0].legend(fontsize=9, frameon=False)
    auc_raw = roc_auc_score(y[~np.isnan(raw)], raw[~np.isnan(raw)])
    auc_fill = roc_auc_score(y, np.where(np.isnan(raw), p0, raw))
    vals_ = [auc_raw, auc_fill, AUC["H8_ring_2-4k"]]
    axs[1].bar(["그냥 비율 k/n\n(충격 0개 15파일 제외)", "그냥 비율\n(충격 0개 = p0)", "보정 비율 (H8)"], vals_, color=["#c9c9c9", "#c9c9c9", "#1f2d4d"], width=.55)
    for i, v in enumerate(vals_):
        axs[1].text(i, v + .005, f"{v:.3f}", ha="center", fontsize=10)
    axs[1].set_ylim(.5, max(vals_) + .06); axs[1].set_ylabel("단변량 AUC (train 150)")
    axs[1].set_title("train에서는 보정 전 비율의 분리도가 오히려 높다 — 보정은 점수가 아니라 안정성 장치", fontsize=10)
    fig.suptitle("H8 보정: 충격 2–3개짜리 파일은 비율이 0 또는 1로 튄다 → 학습 정상 비율 p0 쪽으로 당긴다 (가상 충격 5개)", x=.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, "07_H8H13_고정", "7-2_H8_보정.png")
    L(f"7-2 H8 p0 = {p0:.4f} · 그냥 비율 AUC {auc_raw:.3f} (충격 0개 파일 {int(np.isnan(raw).sum())}개 제외) · 0개 = p0 채움 {auc_fill:.3f} · 보정 AUC {AUC['H8_ring_2-4k']:.3f}")
    L("    주의: train에서는 보정 전이 분리도가 더 높다. 보정의 근거는 점수가 아니라 '충격 적은 파일의 비율이 0 · 1로 튀는 것'을 막는 안정성 (val · test처럼 처음 보는 파일)")
    # 7-3 선택 경쟁에 넣으면: 35개 중 10개 구성의 뽑힘 비율 vs 10+2
    feats = ["H8_ring_2-4k", "H13_share_2-4k", "H3_kurt_1-2k", "SK_200_3k"]
    comp = [S32["new"]["sel"].get(c, 0) for c in feats]
    base = [S32["base"]["sel"].get(c, np.nan) for c in feats]
    p2 = [SP2["p2"]["sel"].get(c, 0) for c in feats]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    xx = np.arange(len(feats)); wd = .26
    for i, (vals, color, nm) in enumerate(((base, "#c9c9c9", "기존 32개 중 10개"), (comp, "#8fb3e0", "35개(+H8 · H13 · H3) 경쟁"), (p2, "#1f2d4d", "10 + H8 · H13 고정 (최종)"))):
        v = np.nan_to_num(vals)
        ax.bar(xx + (i - 1) * wd, v * 100, wd, color=color, label=nm)
        for xi, vi, raw_ in zip(xx + (i - 1) * wd, v, vals):
            ax.text(xi, vi * 100 + 1.5, "후보 아님" if np.isnan(raw_) else f"{vi * 100:.0f}", ha="center", fontsize=8, rotation=90 if np.isnan(raw_) else 0)
    ax.set_xticks(xx, [kname(c) if c in NAME.index else "1–2 kHz 첨도 (H3)" for c in feats], fontsize=9)
    ax.set_ylabel("교차검증 배깅 1000번 중 뽑힌 비율 (%)"); ax.set_ylim(0, 118)
    ax.legend(fontsize=8.5, frameon=False, loc="upper center", ncol=3)
    ax.set_title("경쟁에 맡기면 H13은 2 %만 뽑히고, H3(1–2 kHz 첨도)는 스펙트럼 첨도 자리를 빼앗는다 → 2–4 kHz 두 개는 고정, H3은 뺌", fontsize=10.5)
    save(fig, "07_H8H13_고정", "7-3_선택경쟁_결과.png")
    # 7-4 H3 vs 스펙트럼 첨도: 같은 정보
    r_h3 = np.corrcoef(T["H3_kurt_1-2k"], T["SK_200_3k"])[0, 1]
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    for lab, color, nm in ((0, NOR, "정상"), (1, ABN, "고장")):
        mm = y == lab
        ax.scatter(T.loc[mm, "SK_200_3k"], T.loc[mm, "H3_kurt_1-2k"], s=18, color=color, label=nm, lw=0, alpha=.8)
    ax.set_xscale("log"); ax.set_xlabel("스펙트럼 첨도 · 0.2–3 kHz (log 축)"); ax.set_ylabel("1–2 kHz 첨도 H3 (log₁₀)")
    ax.legend(fontsize=9, frameon=False)
    ax.set_title(f"H3 ↔ 스펙트럼 첨도 상관 {r_h3:.2f} (선택 필터 0.85 초과)\nH3 AUC {roc_auc_score(y, T['H3_kurt_1-2k']):.3f} · 스펙트럼 첨도 AUC {AUC['SK_200_3k']:.3f}", fontsize=10)
    save(fig, "07_H8H13_고정", "7-4_H3_대체관계.png")
    L(f"7-3 뽑힘 비율 기존/경쟁/최종: " + " · ".join(f"{c} {b}/{c_}/{p}" for c, b, c_, p in zip(feats, base, comp, p2)))
    L(f"7-4 H3–SK 상관 {r_h3:.3f} (Pearson, 모델 피처 값 기준)")
    L.write()

# %% G 피처 선택: AUC → 상관 → VIF
if "G" in STAGES:
    L = Log("08_피처선택")
    cand = m10.candidates(T, False)
    assert len(cand) == 32
    au = {c: roc_auc_score(y, T[c]) for c in cand}
    sep = {c: abs(au[c] - .5) for c in cand}
    order = sorted(sep, key=sep.get, reverse=True)
    selcnt = {c: VIEW["sel_final"].get(c, 0) for c in cand}
    # 8-1 후보 32개 분리도 막대
    fig, ax = plt.subplots(figsize=(10, 9))
    yy_ = np.arange(len(order))[::-1]
    colors = ["#1f2d4d" if selcnt[c] >= 6 else ("#8fb3e0" if selcnt[c] > 0 else "#d4d4d4") for c in order]
    ax.barh(yy_, [sep[c] + .5 for c in order], color=colors, height=.7)
    ax.set_yticks(yy_, [kname(c) for c in order], fontsize=8.5)
    for yi, c in zip(yy_, order):
        ax.text(sep[c] + .5 + .004, yi, f"{sep[c] + .5:.3f}" + (" (↓)" if au[c] < .5 else "") + (f"  · 최종 {selcnt[c]}/10" if selcnt[c] else ""), va="center", fontsize=7.5)
    ax.set_xlim(.5, 1.02); ax.set_xlabel("분리도 = max(AUC, 1 − AUC), (↓) = 값이 작을수록 고장")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#1f2d4d", label="최종 모델 10번 중 6번 이상"), Patch(color="#8fb3e0", label="1–5번"), Patch(color="#d4d4d4", label="뽑히지 않음")],
              fontsize=8.5, frameon=False, loc="lower right")
    ax.set_title("1단계: 후보 32개를 단변량 분리도 순으로 줄 세운다 (train 150, 고정 피처 H8 · H13은 후보 밖)", fontsize=10.5)
    save(fig, "08_피처선택", "8-1_후보32_분리도.png")
    # 8-2 상관 히트맵 (분리도 순), |r| > 0.85 표시
    C = T[order].corr()
    fig, ax = plt.subplots(figsize=(11, 9.5))
    im = ax.imshow(C.values, cmap="RdBu_r", vmin=-1, vmax=1)
    hi = np.argwhere((np.abs(C.values) > .85) & ~np.eye(len(order), dtype=bool))
    ax.scatter(hi[:, 1], hi[:, 0], marker="s", s=38, facecolor="none", edgecolor="k", lw=.9)
    ax.set_xticks(range(len(order)), [kname(c) for c in order], rotation=90, fontsize=7)
    ax.set_yticks(range(len(order)), [kname(c) for c in order], fontsize=7)
    fig.colorbar(im, ax=ax, shrink=.7, label="상관 r")
    ax.set_title("2단계: 이미 고른 피처와 |r| > 0.85(검은 네모)이면 건너뛴다 — 같은 정보를 두 번 넣지 않기", fontsize=10.5)
    save(fig, "08_피처선택", "8-2_상관히트맵.png")
    # 8-3 선택 과정 따라가기 (train 150 전체로 한 번, 설명용)
    Ca = C.abs()
    chosen, log_ = [], []
    for c in order:
        blk = [s for s in chosen if Ca.loc[c, s] > m10.R_MAX]
        if blk:
            log_.append((c, "상관", f"{kname(blk[0])}와 |r| {Ca.loc[c, blk[0]]:.2f}"))
        else:
            chosen.append(c)
    from sklearn.preprocessing import StandardScaler
    vif_out = []
    while len(chosen) > 2:
        v = np.diag(np.linalg.pinv(np.corrcoef(StandardScaler().fit_transform(T[chosen]).T)))
        if v.max() > m10.VIF_MAX:
            vif_out.append((chosen[int(v.argmax())], v.max()))
            chosen.pop(int(v.argmax()))
        else:
            break
    final10 = chosen[:m10.K_FEATURES]
    assert final10 == m10.select(T[cand], y), "설명용 재현이 모델 select와 다르다"
    rows_ = []
    for i, c in enumerate(order):
        st = next((("상관 제외", why) for cc, _, why in log_ if cc == c), None) or next((("VIF 제외", f"VIF {vv:.1f}") for cc, vv in vif_out if cc == c), None)
        if st is None:
            st = ("선택", f"{final10.index(c) + 1}번째") if c in final10 else ("11위 밖", "")
        rows_.append((i + 1, kname(c), f"{sep[c] + .5:.3f}", *st))
    fig, ax = plt.subplots(figsize=(10, 9.5))
    ax.axis("off")
    tab = ax.table(cellText=rows_, colLabels=["순위", "피처", "분리도", "결과", "이유"], loc="upper center", cellLoc="left",
                   colWidths=[.07, .38, .1, .13, .32])
    tab.auto_set_font_size(False); tab.set_fontsize(8.5); tab.scale(1, 1.18)
    for (r, c_), cell in tab.get_celld().items():
        cell.set_edgecolor("#e0e0e0")
        if r == 0:
            cell.set_facecolor("#1f2d4d"); cell.get_text().set_color("w")
        elif rows_[r - 1][3] == "선택":
            cell.set_facecolor("#e8eef8")
    ax.set_title("선택 과정 한 번 따라가기 (train 150 전체 기준, 설명용) — 분리도 순 → 상관 0.85 → VIF 10 → 상위 10개 + H8 · H13", fontsize=10.5, loc="left")
    save(fig, "08_피처선택", "8-3_선택과정_따라가기.png")
    # 8-4 실제 모델에서 뽑힌 횟수: 최종 모델 10번 vs 교차검증 1000번
    SP2 = json.load(open(os.path.join(M10, "4_모델비교", "근거", "cv_10p2", "summary.json"), encoding="utf-8"))
    fs_ = sorted(SP2["p2"]["sel"], key=lambda c: -SP2["p2"]["sel"][c])
    fs_ = [c for c in fs_ if SP2["p2"]["sel"][c] >= .01]
    fig, ax = plt.subplots(figsize=(10, 6.5))
    yy_ = np.arange(len(fs_))[::-1]
    ax.barh(yy_ + .18, [SP2["p2"]["sel"][c] * 100 for c in fs_], .36, color="#8fb3e0", label="교차검증 배깅 1000번 중 (%)")
    ax.barh(yy_ - .18, [VIEW["sel_final"].get(c, 0) * 10 for c in fs_], .36, color="#1f2d4d", label="최종 모델 10번 중 (×10 %)")
    ax.set_yticks(yy_, [kname(c) + (" ★고정" if c in m10.PLUS2 else "") for c in fs_], fontsize=8.5)
    ax.set_xlabel("뽑힌 비율 (%)"); ax.legend(fontsize=9, frameon=False, loc="lower right")
    ax.set_title("실제로 뽑힌 피처 — 뾰족함 · 울림 핵심 피처는 거의 항상, 횟수 피처는 70–80 %", fontsize=10.5)
    save(fig, "08_피처선택", "8-4_뽑힌횟수_최종vsCV.png")
    L("8-3 train 150 전체 기준 선택 10개: " + ", ".join(final10))
    L("    상관 제외: " + "; ".join(f"{c}({w})" for c, _, w in log_))
    L("    VIF 제외: " + "; ".join(f"{c}({v:.1f})" for c, v in vif_out))
    L("8-1 분리도 순: " + ", ".join(f"{c} {sep[c] + .5:.3f}" for c in order))
    L.write()

# %% 공통: 학습 · 기여도 (H · I · J)
import shutil  # noqa: E402

V_SPEC = os.path.join(M10, "7_코드", "뷰어_데이터.py")
if STAGES & set("HIJV"):
    import importlib.util
    _s = importlib.util.spec_from_file_location("viewer10", V_SPEC)
    VW = importlib.util.module_from_spec(_s); _s.loader.exec_module(VW)
    CAND = m10.candidates(T, False)
    FORCED = list(m10.PLUS2)
    SP2 = json.load(open(os.path.join(M10, "4_모델비교", "근거", "cv_10p2", "summary.json"), encoding="utf-8"))
    assert SP2["names"] == tn
    P_CV = np.load(os.path.join(M10, "4_모델비교", "근거", "cv_10p2", "prob_p2.npy")).mean(0)   # train: CV 20회 OOF 평균 확률
    SUB = os.path.join(M10, "6_최종·제출", "제출")
    PV = pd.read_csv(os.path.join(SUB, "submission_val_10p2_상세.csv"), encoding="utf-8-sig").set_index("file")
    PS = pd.read_csv(os.path.join(SUB, "submission_test_10p2_상세.csv"), encoding="utf-8-sig").set_index("file")
    THR = 0.360
    assert int(PV.label.sum()) == 17 and int(PS.label.sum()) == 15
    RAW_CSV, AC_NPY = os.path.join(CACHE, "발표_10p2_train_raw.csv"), os.path.join(CACHE, "발표_10p2_train_ac.npy")
    if os.path.exists(RAW_CSV):
        XR, ACR = pd.read_csv(RAW_CSV, encoding="utf-8-sig"), np.load(AC_NPY)
    else:
        XR, ACR = m10.tables(Xt, tn)
        XR.to_csv(RAW_CSV, index=False, encoding="utf-8-sig"); np.save(AC_NPY, ACR)
    MODELS = VW.bag_models(T, y, 786, CAND, FORCED)            # 최종 모델 = run_predict의 바깥 배깅(seed 777 + 9)과 같음
    Fx = F.set_index("file")

    def contrib_files(names):
        b_, C_, p_ = VW.contrib(MODELS, Fx.loc[names].reset_index(drop=True))
        return b_, pd.DataFrame(C_, index=names).reindex(columns=USED).fillna(0), pd.Series(p_, index=names)

    BIAS, C_VT, P_VT = contrib_files(vn + sn)
    assert np.abs(P_VT[sn].values - PS.loc[sn, "prob"].values).max() < 0.002, "다시 만든 최종 모델이 제출 사본 확률과 다르다"
    # train OOF 기여도 (T-2와 같은 5-fold: fold마다 prep · 배깅을 학습 fold로 다시). 캐시
    OOF_CSV = os.path.join(CACHE, "발표_10p2_train_oof_contrib.csv")
    if os.path.exists(OOF_CSV):
        C_TR = pd.read_csv(OOF_CSV, encoding="utf-8-sig", index_col=0)
    else:
        from sklearn.model_selection import StratifiedKFold
        rows_c, p_oof, b_oof = {}, np.zeros(nt), np.zeros(nt)
        for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(np.arange(nt), y):
            Xk = m10.prep(XR, ACR, y, a)
            mk = VW.bag_models(Xk.iloc[a], y[a], 786, CAND, FORCED)
            bk, Ck, pk = VW.contrib(mk, Xk.iloc[b].reset_index(drop=True))
            for j, i in enumerate(b):
                rows_c[tn[i]] = {f: Ck[f][j] for f in Ck}
            p_oof[b], b_oof[b] = pk, bk
        C_TR = pd.DataFrame.from_dict(rows_c, orient="index").reindex(index=tn).fillna(0)
        C_TR["_bias"], C_TR["_prob"] = b_oof, p_oof
        C_TR.to_csv(OOF_CSV, encoding="utf-8-sig")
    FCOLS = [c for c in C_TR.columns if not c.startswith("_")]
    GROUP = {c: NAME.loc[c, "묶음"] for c in set(FCOLS) | set(USED)}
    GCOL = {"충격 뾰족함": "#c0392b", "충격 횟수": "#e67e22", "울림 주파수": "#1f6fb2", "울림 대역": "#6aa6d8", "크기 · 모양": "#9a9a9a"}

# %% H 배깅 · 임계값
if "H" in STAGES:
    L = Log("09_배깅_임계값")
    f2 = np.array(SP2["p2"]["f2"]); miss = np.array(SP2["p2"]["miss"]); fa = np.array(SP2["p2"]["fa"])
    assert abs(f2.mean() - .929) < .001 and abs(f2.std(ddof=1) - .017) < .002, (f2.mean(), f2.std(ddof=1))
    # 9-1 반복별 F2 · 놓침 · 오경보
    fig, axs = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw=dict(height_ratios=[1.4, 1]))
    r_ = np.arange(1, 21)
    axs[0].plot(r_, f2, "o-", color=ABN, lw=1.6, ms=5)
    axs[0].axhline(f2.mean(), color=MUTED, ls="--", lw=1)
    axs[0].fill_between([.5, 20.5], f2.mean() - f2.std(ddof=1), f2.mean() + f2.std(ddof=1), color=MUTED, alpha=.12, lw=0)
    axs[0].text(20.6, f2.mean(), f" 평균 {f2.mean():.3f}\n ± {f2.std(ddof=1):.3f}", va="center", fontsize=9)
    axs[0].set_ylabel("F2"); axs[0].set_title("같은 분할 20회 중첩 교차검증 — 분할을 바꿀 때마다 F2가 얼마나 흔들리나", fontsize=10.5)
    axs[1].bar(r_ - .2, miss, .4, color=ABN, label=f"놓친 고장 (평균 {miss.mean():.2f})")
    axs[1].bar(r_ + .2, fa, .4, color=NOR, label=f"오경보 (평균 {fa.mean():.2f})")
    axs[1].set_ylabel("개 / 회"); axs[1].set_xlabel("반복 (매번 다른 5-fold 분할)"); axs[1].legend(fontsize=9, frameon=False, ncol=2)
    axs[1].set_xticks(r_)
    fig.tight_layout()
    save(fig, "09_배깅_임계값", "9-1_반복별_F2_놓침_오경보.png")
    L(f"9-1 F2 {f2.mean():.3f} ± {f2.std(ddof=1):.3f} (최저 {f2.min():.3f} · 최고 {f2.max():.3f}) · 놓침 {miss.mean():.2f} · 오경보 {fa.mean():.2f} / 회")

    # 9-2 배깅: 모델 10개 각각의 확률은 흔들리고 평균은 안정 (val · test 80개)
    Xvt = Fx.loc[vn + sn].reset_index(drop=True)
    each = np.array([mm.predict_proba(Xvt[fe])[:, 1] for fe, mm in MODELS])          # (10, 80)
    mean_ = each.mean(0)
    order_ = np.argsort(mean_)
    fig, ax = plt.subplots(figsize=(13, 4.6))
    xx = np.arange(len(order_))
    for i, o in enumerate(order_):
        ax.plot([i, i], [each[:, o].min(), each[:, o].max()], color="#c9c9c9", lw=2.2, solid_capstyle="round", zorder=1)
    ax.scatter(np.repeat(xx, 10), each[:, order_].T.ravel(), s=6, color=MUTED, zorder=2, label="모델 10개 각각")
    ax.scatter(xx, mean_[order_], s=30, c=np.where(mean_[order_] >= THR, ABN, NOR), zorder=3, label="10개 평균 (색 = 판정)")
    ax.axhline(THR, color=INK, lw=1.2, ls="--")
    ax.text(len(xx) + .5, THR, f" 임계값 {THR}", va="center", fontsize=9)
    flip = int(((each >= THR) != (mean_ >= THR)).any(0).sum())
    ax.set_xticks([]); ax.set_xlabel("val · test 80개 (평균 확률 순)"); ax.set_ylabel("고장 확률")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    ax.set_title(f"왜 배깅인가 — 고장이 30개뿐이라 한 번 학습한 모델은 뽑힌 파일에 따라 흔들린다. 80개 중 {flip}개는 모델 10개의 판정이 서로 갈리지만 평균으로 정한다", fontsize=10.5)
    save(fig, "09_배깅_임계값", "9-2_배깅_모델10개_흔들림.png")
    spread = each.max(0) - each.min(0)
    L(f"9-2 val · test 80개: 모델 10개 확률 범위(최대 − 최소) 중앙 {np.median(spread):.3f} · 최대 {spread.max():.3f} · 모델끼리 판정이 갈리는 파일 {flip}개")

    # 9-3 임계값: run_predict와 같은 안쪽 5-fold OOF 확률을 다시 만들어 F2 곡선 → 0.360
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import fbeta_score
    inner = np.zeros(nt)
    for j, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(np.arange(nt), y)):
        Xi = m10.prep(XR, ACR, y, a)
        inner[b] = m10.bag(Xi.iloc[a], y[a], Xi.iloc[b], 777 + j, CAND, forced=FORCED)
    thr_re = m10.threshold(y, inner)
    assert abs(thr_re - THR) < 1e-9, thr_re
    f2c = np.array([fbeta_score(y, inner >= t, beta=2) for t in m10.TS])
    ok = m10.TS[f2c >= f2c.max() - m10.THR_TOL]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.plot(m10.TS, f2c, color="#1f2d4d", lw=1.8)
    ax.axhspan(f2c.max() - m10.THR_TOL, f2c.max(), color="#f5c518", alpha=.25, lw=0)
    ax.axvspan(ok.min(), ok.max(), color="#f5c518", alpha=.25, lw=0)
    ax.axvline(THR, color=ABN, lw=1.6)
    ax.text(THR, f2c.min(), f" 임계값 {THR:.3f}\n = 구간 {ok.min():.2f}–{ok.max():.2f}의 가운데", color=ABN, fontsize=9, va="bottom")
    ax.text(m10.TS[-1], f2c.max(), f"F2 최고 {f2c.max():.3f}\n− 0.02 안쪽 ", ha="right", va="top", fontsize=8.5)
    ax.set_xlabel("임계값"); ax.set_ylabel("F2 (train 안쪽 5-fold OOF)")
    ax.set_title("임계값 정하기 — F2가 최고에서 0.02 안쪽인 구간의 가운데. 한 점(최고)이 아니라 구간 가운데라 우연에 덜 흔들린다. val · test는 보지 않음", fontsize=10.5)
    save(fig, "09_배깅_임계값", "9-3_임계값_F2곡선.png")
    L(f"9-3 안쪽 5-fold 재현 임계값 {thr_re:.3f} (= 제출 0.360) · F2 최고 {f2c.max():.3f} · 구간 {ok.min():.2f}–{ok.max():.2f}")
    L.write()

# %% I 기여도: 무엇이 판정을 만드나, 왜 잘 나누나
if "I" in STAGES:
    L = Log("10_기여도")
    Ct = C_TR[FCOLS]
    ytr_ = y
    # 10-1 피처별 평균 |기여| + 고장 · 정상 평균 기여
    imp = Ct.abs().mean().sort_values(ascending=True)
    imp = imp[imp > 1e-4]
    fig, axs = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw=dict(width_ratios=[1, 1.2]), sharey=True)
    yy_ = np.arange(len(imp))
    axs[0].barh(yy_, imp.values, color=[GCOL[GROUP[c]] for c in imp.index], height=.7)
    axs[0].set_yticks(yy_, [kname(c) for c in imp.index], fontsize=9)
    axs[0].set_xlabel("평균 |기여| (확률 단위)"); axs[0].set_title("얼마나 크게 움직이나", fontsize=10.5)
    ma = Ct[ytr_ == 1].mean()[imp.index]; mn = Ct[ytr_ == 0].mean()[imp.index]
    axs[1].barh(yy_ + .2, ma.values, .4, color=ABN, label="고장 30 평균")
    axs[1].barh(yy_ - .2, mn.values, .4, color=NOR, label="정상 120 평균")
    axs[1].axvline(0, color=INK, lw=.8)
    axs[1].set_xlabel("평균 기여 (+ = 고장 쪽으로 민다)"); axs[1].set_title("어느 쪽으로 미나: 고장은 오른쪽, 정상은 왼쪽", fontsize=10.5)
    axs[1].legend(fontsize=9, frameon=False, loc="lower right")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=v, label=k) for k, v in GCOL.items() if k != "크기 · 모양"], loc="upper right", ncol=4, fontsize=9, frameon=False, bbox_to_anchor=(1, 1.0))
    fig.suptitle("피처 기여도 (train 150, 5-fold OOF 나무 경로 분해: 확률 = 출발점 + 피처별 기여 합)", x=.01, ha="left", fontsize=11.5, y=1.02)
    fig.tight_layout()
    save(fig, "10_기여도", "10-1_피처별_기여도.png")
    gsum = Ct.T.groupby(lambda c: GROUP[c]).sum().T
    L("10-1 평균 |기여| 상위: " + ", ".join(f"{c} {imp[c]:.3f}" for c in imp.index[::-1][:8]))
    L("     묶음별 평균 기여 (고장 / 정상): " + " · ".join(f"{g} {gsum.loc[ytr_ == 1, g].mean():+.3f} / {gsum.loc[ytr_ == 0, g].mean():+.3f}" for g in gsum.columns))
    L(f"     OOF 확률로 판정(≥ {THR}): 고장 {int((C_TR['_prob'][ytr_ == 1] >= THR).sum())}/30 · 오경보 {int((C_TR['_prob'][ytr_ == 0] >= THR).sum())}/120 (CV 1회 분할이라 팀 20회 평균과 조금 다름)")

    # 10-2 값 ↔ 기여: 상위 8개
    top = list(imp.index[::-1][:8])
    fig, axs = plt.subplots(2, 4, figsize=(16, 7.5))
    for a, c in zip(axs.ravel(), top):
        v = T[c].values
        for lab, color in ((0, NOR), (1, ABN)):
            mm = ytr_ == lab
            a.scatter(v[mm], Ct.loc[mm, c], s=14, color=color, alpha=.75, lw=0)
        a.axhline(0, color=INK, lw=.7)
        a.set_title(kname(c), fontsize=10)
        a.set_xlabel("피처 값" + ("" if c in ("R_frac_2_5k", "SK_200_3k", "H8_ring_2-4k", "H13_share_2-4k") else " (log)"), fontsize=8.5)
        a.set_ylabel("기여", fontsize=8.5)
        if c == "SK_200_3k":
            a.set_xscale("log")
    fig.suptitle("왜 잘 나누나 — 값이 정상 범위를 넘는 순간 기여가 음(정상 쪽)에서 양(고장 쪽)으로 계단처럼 바뀐다 (점 = train 파일, 파랑 정상 · 주황 고장)",
                 x=.01, ha="left", fontsize=11.5)
    fig.tight_layout()
    save(fig, "10_기여도", "10-2_값과기여_상위8.png")

    # 10-3 파일 × 피처 기여 지도 (확률 순)
    ordf = C_TR["_prob"].sort_values().index
    M_ = Ct.loc[ordf, list(imp.index[::-1])].T
    fig, ax = plt.subplots(figsize=(16, 6))
    lim = np.percentile(np.abs(M_.values), 99)
    im = ax.imshow(M_.values, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
    ax.set_yticks(range(len(M_)), [kname(c) for c in M_.index], fontsize=8.5)
    lab_ = y[[tn.index(n) for n in ordf]]
    for i, l_ in enumerate(lab_):
        ax.add_patch(plt.Rectangle((i - .5, -1.6), 1, .9, color=ABN if l_ else NOR, clip_on=False))
    ax.set_ylim(len(M_) - .5, -1.7)
    cut = int((C_TR["_prob"].loc[ordf] < THR).sum())
    ax.axvline(cut - .5, color=INK, lw=1.4)
    ax.text(cut - .5, len(M_) - .2, f" ← 정상 판정 | 고장 판정 →", fontsize=9, va="top")
    ax.set_xticks([]); ax.set_xlabel("train 150 파일 (OOF 확률 순, 맨 위 띠 = 실제 라벨)")
    fig.colorbar(im, ax=ax, shrink=.8, label="기여 (빨강 = 고장 쪽)")
    ax.set_title("파일마다 어떤 피처가 판정을 만들었나 — 고장 판정 쪽은 뾰족함 · 울림이 함께 빨갛다", fontsize=10.5)
    save(fig, "10_기여도", "10-3_파일x피처_기여지도.png")

    # 10-4 대표 파일 분해: 대표 정상 · 대표 고장(OOF) · test 경계 020 · 035(최종 모델)
    cases = [(REP_N, "train 대표 정상", Ct.loc[REP_N], C_TR.loc[REP_N, "_bias"], C_TR.loc[REP_N, "_prob"]),
             (REP_A, "train 대표 고장", Ct.loc[REP_A], C_TR.loc[REP_A, "_bias"], C_TR.loc[REP_A, "_prob"]),
             ("test_035", "test 고장 판정 (여유 +0.11)", C_VT.loc["test_035"], BIAS, P_VT["test_035"]),
             ("test_020", "test 정상 판정 (경계 -0.01)", C_VT.loc["test_020"], BIAS, P_VT["test_020"])]
    fig, axs = plt.subplots(1, 4, figsize=(17, 5.6))
    for a, (n, ttl, c_, b_, p_) in zip(axs, cases):
        top_ = c_.sort_values(key=np.abs, ascending=False)[:8]
        rest = float(c_.sum() - top_.sum())
        steps = list(top_.items()) + [("나머지 피처", rest)]
        cum = b_                                                      # 위에서 아래로: 출발점 → 큰 기여부터 차례로 → 최종 확률
        for i, (f, v) in enumerate(steps):
            a.barh(i, v, left=cum, color=(ABN if v > 0 else NOR) if f != "나머지 피처" else "#bdbdbd", height=.62)
            a.plot([cum + v, cum + v], [i + .31, i + .69], color="#777", lw=.6)
            cum += v
        a.plot([p_], [len(steps) - .5], "D", color=ABN if p_ >= THR else NOR, ms=7, clip_on=False)
        a.axvline(b_, color=MUTED, lw=1, ls=":")
        a.axvline(THR, color=INK, lw=1.4)
        a.set_yticks(range(len(steps)), [kname(f) if f in NAME.index else f for f, _ in steps], fontsize=8.5)
        a.invert_yaxis()
        a.set_xlim(0, 1)
        a.set_title(f"{n} — {ttl}\n확률 {p_:.3f} ({'고장' if p_ >= THR else '정상'} 판정)", fontsize=9.5)
        a.set_xlabel("확률 (점선 = 출발점, 실선 = 임계값 0.36)", fontsize=8.5)
    fig.suptitle("한 파일의 판정 해부 — 출발점에서 피처마다 고장 쪽(주황) · 정상 쪽(파랑)으로 밀어 최종 확률이 된다 (큰 기여 8개 + 나머지, ◆ = 최종 확률)", x=.01, ha="left", fontsize=11.5)
    fig.tight_layout()
    save(fig, "10_기여도", "10-4_대표파일_판정해부.png")
    for n, ttl, c_, b_, p_ in cases:
        L(f"10-4 {n}: 출발점 {b_:.3f} → 확률 {p_:.3f} · 큰 기여 " + ", ".join(f"{f} {v:+.3f}" for f, v in c_.sort_values(key=np.abs, ascending=False)[:4].items()))
    # 10-5 묶음 평면 (T-2 그림 복사)
    shutil.copy(os.path.join(ROOT, "6_TEST_단계", "T-2_최종후보_경계", "자료", "figs", "경계_충격울림.png"), os.path.join(folder("10_기여도"), "10-5_충격x울림_기여평면(T-2).png"))
    L.write()

# %% J EDA 브라우저 한 파일 카드 재현 (EDA뷰어 '한 개씩 보기'와 같은 구성)
if "J" in STAGES:
    L = Log("11_EDA브라우저")
    nor_idx = y == 0
    fP, Pn = signal.welch(np.vstack([hp10(SIG[n]) for n in tn]), FS, nperseg=2048)
    LPn = np.log10(Pn + 1e-20)
    for n, lab, color in ((REP_N, "정상", NOR), (REP_A, "고장", ABN)):
        x = hp10(SIG[n]); tt = np.arange(len(x)) / FS
        fig = plt.figure(figsize=(16, 9))
        gs = fig.add_gridspec(3, 3, width_ratios=[2.2, 1, 1.3], hspace=.55, wspace=.28)
        a = fig.add_subplot(gs[0, :2]); a.plot(tt, x, color=color, lw=.45); a.set_title("파형 2초 (10 Hz 고역)", fontsize=10); a.set_xlabel("s"); a.set_ylabel("g")
        k = int(np.abs(x).argmax())
        a = fig.add_subplot(gs[1, 1]); sl = slice(max(k - 500, 0), k + 500)
        a.plot((np.arange(len(x))[sl] - k) / FS * 1000, x[sl], color=color, lw=.7); a.set_title("최대 |진폭| ±20 ms", fontsize=10); a.set_xlabel("ms")
        a = fig.add_subplot(gs[1, 0]); f_, t_, S_ = signal.spectrogram(x, FS, nperseg=512, noverlap=448)
        a.pcolormesh(t_, f_ / 1000, 10 * np.log10(S_ + 1e-20), shading="gouraud", cmap="inferno", rasterized=True,
                     vmin=np.percentile(10 * np.log10(S_ + 1e-20), 20), vmax=np.percentile(10 * np.log10(S_ + 1e-20), 99.95))
        a.set_title("스펙트로그램", fontsize=10); a.set_ylabel("kHz"); a.set_xlabel("s")
        a = fig.add_subplot(gs[2, 0])
        env = np.abs(signal.hilbert(x)); thr = np.median(env) * 6
        xs_, w_, s_, pk_ = whiten_parts(SIG[n])
        a.plot(tt, env, color=color, lw=.5); a.axhline(thr, color="#c0392b", ls="--", lw=1)
        a.plot((pk_ + m10.TR + m10.P) / FS, np.full(len(pk_), env.max() * 1.05), "v", color="#c0392b", ms=6)
        a.set_title(f"포락선 · 6× 문턱 · 8σ 충격 ▼ {len(pk_)}개", fontsize=10); a.set_xlabel("s")
        a = fig.add_subplot(gs[2, 1])
        f1, P1 = signal.welch(x, FS, nperseg=2048)
        a.fill_between(fP / 1000, *np.percentile(LPn[nor_idx], [5, 95], 0), color=NOR, alpha=.18, lw=0, label="정상 5–95 %")
        a.plot(fP / 1000, np.median(LPn[y == 1], 0), color=ABN, lw=.9, ls="--", label="고장 중앙")
        a.plot(f1 / 1000, np.log10(P1 + 1e-20), color=INK, lw=.9, label="이 파일")
        a.set_title("PSD — 정상 띠와 비교", fontsize=10); a.set_xlabel("kHz"); a.legend(fontsize=7.5, frameon=False)
        # 정보 카드: 모델 피처 값의 정상 120 중 백분위 + 기여
        a = fig.add_subplot(gs[:, 2]); a.axis("off")
        cc = Ct_ = C_TR[FCOLS].loc[n]
        rows_ = []
        for c in USED:
            pct = (T.loc[nor_idx, c] < T.set_index("file").loc[n, c]).mean() * 100
            rows_.append((kname(c), f"{pct:.0f}", f"{cc.get(c, 0):+.3f}"))
        rows_.sort(key=lambda r: -abs(float(r[2])))
        tab = a.table(cellText=rows_, colLabels=["피처", "정상 중 %", "기여"], loc="upper center", cellLoc="left", colWidths=[.62, .18, .2])
        tab.auto_set_font_size(False); tab.set_fontsize(8.5); tab.scale(1, 1.32)
        for (r, c_), cell in tab.get_celld().items():
            cell.set_edgecolor("#e0e0e0")
            if r == 0:
                cell.set_facecolor("#1f2d4d"); cell.get_text().set_color("w")
            elif c_ == 2:
                v = float(rows_[r - 1][2]); cell.set_facecolor("#fbe0d4" if v > .01 else ("#dbe8f8" if v < -.01 else "w"))
        a.set_title(f"모델 판단: OOF 확률 {C_TR.loc[n, '_prob']:.3f} → {'고장' if C_TR.loc[n, '_prob'] >= THR else '정상'}", fontsize=10.5, loc="left")
        fig.suptitle(f"EDA 브라우저 한 파일 보기 (재현) — {lab} {n}: 파형 · 확대 · 스펙트로그램 · 포락선 · PSD를 한 화면에서 보고 피처를 정했다", x=.01, ha="left", fontsize=12, color=INK)
        save(fig, "11_EDA브라우저", f"11-{1 if lab == '정상' else 2}_한파일카드_{lab}_{n}.png")
        L(f"11 {lab} {n}: 충격 {len(pk_)}개 · OOF 확률 {C_TR.loc[n, '_prob']:.3f}")
    L("뷰어 원본: 이전_단계/3_단계/2_EDA/EDA뷰어/EDA뷰어.html (브라우저로 열기, 39 MB, 공유 zip에는 넣지 않음)")
    L.write()

# %% V val · test 포함 (라벨 없이 볼 수 있는 것): 분포 · 확률 · t-SNE · train 범위 안인가 · 놓치는 고장 유형이 있나
if "V" in STAGES:
    L = Log("B1_val_test_분포")
    T1 = os.path.join(ROOT, "6_TEST_단계", "T-1_10p2_tSNE", "자료")
    lab_v, lab_s = PV.loc[vn, "label"].values, PS.loc[sn, "label"].values
    # B1-1 기여도 상위 8개 피처를 4집단으로: train 정상 · train 고장 · val · test (val · test 색 = 10+2 판정)
    imp_ = C_TR[FCOLS].abs().mean().sort_values(ascending=False)
    top = list(imp_.index[:8])
    fig, axs = plt.subplots(2, 4, figsize=(16, 8))
    rng = np.random.default_rng(0)
    for a, c in zip(axs.ravel(), top):
        groups = [(T.loc[T.y == 0, c].values, 0, NOR, None), (T.loc[T.y == 1, c].values, 1, ABN, None),
                  (Fx.loc[vn, c].values, 2, None, lab_v), (Fx.loc[sn, c].values, 3, None, lab_s)]
        for v, k, color, lab in groups:
            xx = k + rng.uniform(-.18, .18, len(v))
            if lab is None:
                a.scatter(xx, v, s=12, color=color, alpha=.7, lw=0)
            else:
                a.scatter(xx[lab == 0], v[lab == 0], s=22, facecolor="white", edgecolor=NOR, lw=1.1)
                a.scatter(xx[lab == 1], v[lab == 1], s=22, facecolor="white", edgecolor=ABN, lw=1.3)
            a.hlines(np.median(v), k - .26, k + .26, color="#1f2d4d", lw=2)
        lo_, hi_ = np.percentile(T.loc[T.y == 0, c], [5, 95])
        a.axhspan(lo_, hi_, color=NOR, alpha=.07, lw=0)
        a.set_xticks(range(4), ["train\n정상", "train\n고장", "val", "test"], fontsize=8.5)
        a.set_title(kname(c), fontsize=10)
        if c == "SK_200_3k":
            a.set_yscale("log")
        a.grid(axis="y", alpha=.25)
    fig.suptitle("val · test도 같은 피처 공간에 놓인다 — 기여도 상위 8개 피처 (파란 띠 = train 정상 5–95 %, val · test 빈 원의 테두리 = 10+2 판정: 파랑 정상 · 주황 고장)",
                 x=.01, ha="left", fontsize=11.5)
    fig.tight_layout()
    save(fig, "B1_val_test_분포", "B1-1_피처분포_4집단.png")
    for c in top:
        nl = T.loc[T.y == 0, c]
        L(f"{c}: 중앙 train 정상 {nl.median():.3f} · train 고장 {T.loc[T.y == 1, c].median():.3f} · val {Fx.loc[vn, c].median():.3f} · test {Fx.loc[sn, c].median():.3f}")
    # B1-2 확률 분포 (T-2 확률 축 복사)
    shutil.copy(os.path.join(ROOT, "6_TEST_단계", "T-2_최종후보_경계", "자료", "figs", "경계_확률축.png"), os.path.join(folder("B1_val_test_분포"), "B1-2_확률축_train_val_test(T-2).png"))
    L(f"B1-2 판정: val 고장 {int(lab_v.sum())}/40 · test 고장 {int(lab_s.sum())}/40 (임계값 {THR}, ±0.05 경계 val 006 · 036 · test 020 · 022 · 040)")
    L.write()

    # B2 t-SNE (T-1 복사)
    for src_, dst in (("01_tSNE_test.png", "B2-1_tSNE_test.png"), ("02_tSNE_val.png", "B2-2_tSNE_val.png"), ("03_tSNE_전체.png", "B2-3_tSNE_전체.png")):
        shutil.copy(os.path.join(T1, "figs", src_), os.path.join(folder("B2_tSNE"), dst))

    # B3 train 범위 안인가: 원래 15열 공간에서 가장 가까운 train까지 거리 (T-1과 같은 눈금 · 정의)
    L = Log("B3_train범위_확인")
    from sklearn.neighbors import NearestNeighbors
    A_ = Fx.loc[tn + vn + sn, USED].values.astype(float)
    ref = A_[:nt][y == 0]
    med_ = np.median(ref, 0)
    sc_ = np.maximum(1.4826 * np.median(np.abs(ref - med_), 0), .5 * ref.std(0)) + 1e-9
    Z_ = np.clip((A_ - med_) / sc_, -20, 20)
    nn_ = NearestNeighbors(n_neighbors=6).fit(Z_[:nt])
    dtt, itt = nn_.kneighbors(Z_[:nt]); d_tr = dtt[:, 1]; i_tr = itt[:, 1:]
    dq, iq = nn_.kneighbors(Z_[nt:], n_neighbors=5)
    D_TT = float(np.median(d_tr))
    rel_tr, rel_q = d_tr / D_TT, dq[:, 0] / D_TT
    q95 = float(np.percentile(rel_tr, 95))
    names_q = vn + sn
    labq = np.r_[lab_v, lab_s]
    nbab = y[iq].sum(1)
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw=dict(width_ratios=[1.2, 1]))
    rng = np.random.default_rng(1)
    sets_ = [("train\n(자기 제외)", rel_tr, np.where(y == 1, ABN, NOR), None), ("val", rel_q[:nv], None, lab_v), ("test", rel_q[nv:], None, lab_s)]
    for k, (nm, v, cols_, lab) in enumerate(sets_):
        xx = k + rng.uniform(-.2, .2, len(v))
        if lab is None:
            axs[0].scatter(xx, v, s=12, c=cols_, alpha=.6, lw=0)
        else:
            axs[0].scatter(xx, v, s=26, facecolor="white", edgecolor=np.where(lab == 1, ABN, NOR), lw=1.2)
            for x_, v_, n_ in zip(xx, v, names_q[:nv] if nm == "val" else names_q[nv:]):
                if v_ > q95:
                    axs[0].annotate(n_.split("_")[1], (x_, v_), xytext=(4, 0), textcoords="offset points", fontsize=7.5)
    axs[0].axhline(q95, color="#c0392b", ls="--", lw=1.2)
    axs[0].text(2.45, q95, f" train 95 %\n ({q95:.1f})", va="center", fontsize=8.5, color="#c0392b")
    axs[0].set_xticks(range(3), [s[0] for s in sets_]); axs[0].set_ylabel("가장 가까운 train까지 거리\n÷ train끼리 거리 중앙값")
    axs[0].set_title("val · test가 train이 덮는 영역 안에 있나 (원래 15열 공간)", fontsize=10.5)
    # 오른쪽: 판정별로 가까운 train 5개 중 고장 수
    for k, (lab_, nm) in enumerate(((0, "정상 판정"), (1, "고장 판정"))):
        for j, (st, sl_) in enumerate((("val", slice(0, nv)), ("test", slice(nv, nv + ns)))):
            mm = labq[sl_] == lab_
            cnt = np.bincount(nbab[sl_][mm], minlength=6)
            axs[1].bar(np.arange(6) + (k * 2 + j - 1.5) * .2, cnt, .2, color=[NOR, "#8fb3e0", ABN, "#f4a582"][k * 2 + j], label=f"{st} {nm} ({mm.sum()})")
    axs[1].set_xticks(range(6)); axs[1].set_xlabel("가까운 train 5개 중 고장 수"); axs[1].set_ylabel("파일 수")
    axs[1].legend(fontsize=8.5, frameon=False)
    axs[1].set_title("고장 판정 파일의 이웃은 train 고장, 정상 판정의 이웃은 train 정상", fontsize=10.5)
    out_n = [n for n, r in zip(names_q, rel_q) if r > q95]
    n_v_out, n_s_out = sum(n.startswith("val") for n in out_n), sum(n.startswith("test") for n in out_n)
    fig.suptitle(f"train 95 % 거리 밖: test {n_s_out}/40 · val {n_v_out}/40 — test는 거의 모두 train에서 본 정상 · 고장과 닮았다 (val은 측정 조건 이동으로 더 벗어남)", x=.01, ha="left", fontsize=11.5)
    fig.tight_layout()
    save(fig, "B3_train범위_확인", "B3-1_가장가까운train_거리.png")
    L(f"B3-1 train끼리 최근접 거리 중앙 {D_TT:.2f} · train 95 % 상대거리 {q95:.2f} · 그보다 먼 val · test: " + ", ".join(f"{n}({r:.1f}, 판정 {int(l)}, 이웃 고장 {int(b)}/5)" for n, r, l, b in zip(names_q, rel_q, labq, nbab) if r > q95))
    for st, sl_ in (("val", slice(0, nv)), ("test", slice(nv, nv + ns))):
        for lab_ in (0, 1):
            mm = labq[sl_] == lab_
            L(f"     {st} {'고장' if lab_ else '정상'} 판정 {mm.sum()}개: 이웃 고장 수 평균 {nbab[sl_][mm].mean():.1f}")
    L.write()

    # B4 모델이 놓치는 train 고장 유형이 val · test에 있나: train에서 20회 중 10회 이상 틀린 고장 = abn_002(20/20, 8.3 kHz형)
    L = Log("B3_놓치는유형_확인")
    wrong = dict(zip(tn, SP2["p2"]["wrong"]))
    hard = [n for n in tn if n.startswith("abn") and wrong[n] >= 10]
    L("train에서 10/20 이상 놓친 고장: " + ", ".join(f"{n}({wrong[n]}/20)" for n in hard) + " · 나머지 고장은 2/20 이하")
    S2 = pd.read_csv(os.path.join(T1, "abn002_유사.csv"), encoding="utf-8-sig")
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw=dict(width_ratios=[1.25, 1]))
    a = axs[0]
    tr_ = S2[S2.set == "train"]
    a.scatter(tr_.loc[tr_.y == 0, "W83"], tr_.loc[tr_.y == 0, "P83"], s=14, color=NOR, alpha=.55, lw=0, label="train 정상")
    a.scatter(tr_.loc[tr_.y == 1, "W83"], tr_.loc[tr_.y == 1, "P83"], s=22, color=ABN, lw=0, label="train 고장")
    for st, mk in (("val", "s"), ("test", "^")):
        d_ = S2[S2.set == st]
        a.scatter(d_.W83, d_.P83, s=40, marker=mk, facecolor="white", edgecolor=VAL if st == "val" else INK, lw=1.2, label=st)
    a.add_patch(plt.Rectangle((150, .75), 450, 1.0, color="#f5c518", alpha=.18, lw=0))
    a.text(155, 1.6, "8.3 kHz 봉우리가 넓고 높은 곳\n(돌출 ≥ 0.75 · 폭 ≥ 150 Hz)", fontsize=8.5, va="top")
    for n in ("abn_002", "abn_029", "abn_006", "abn_010", "abn_030", "val_001", "test_018", "test_035"):
        r_ = S2[S2.file == n].iloc[0]
        a.annotate(n.replace("abn_", "A").replace("val_", "v").replace("test_", "t") + (" (20/20 놓침)" if n == "abn_002" else (" 지속음" if n == "val_001" else "")),
                   (r_.W83, r_.P83), xytext=(5, -12) if n in ("abn_002", "abn_030") else (5, 3), textcoords="offset points", fontsize=8, color=INK)
    a.set_xlabel("8.20–8.45 kHz 봉우리 폭 (Hz)"); a.set_ylabel("봉우리 돌출 (dec)")
    a.set_xlim(0, 460); a.set_ylim(-.2, 1.65)
    a.legend(fontsize=8.5, frameon=False, loc="lower right")
    a.set_title("abn_002형(8.3 kHz로만 우는 조용한 고장)은 train 고장 5개뿐, val · test에는 없다", fontsize=10.5)
    # 오른쪽: abn_002와의 8 kHz대 돌출 곡선 상관
    b_ = axs[1]
    rng = np.random.default_rng(2)
    for k, (st, color) in enumerate((("train", None), ("val", VAL), ("test", INK))):
        d_ = S2[(S2.set == st) & (S2.file != "abn_002")]
        xx = k + rng.uniform(-.2, .2, len(d_))
        if st == "train":
            b_.scatter(xx, d_.r_8k, s=12, c=np.where(d_.y == 1, ABN, NOR), alpha=.6, lw=0)
            for x_, (_, r_) in zip(xx, d_.iterrows()):
                if r_.r_8k > .8:
                    b_.annotate(r_.file.replace("abn_", "A"), (x_, r_.r_8k), xytext=(4, 0), textcoords="offset points", fontsize=7.5)
        else:
            b_.scatter(xx, d_.r_8k, s=24, facecolor="white", edgecolor=color, lw=1.1)
    q95_r = S2[(S2.set == "train") & (S2.y == 0)].r_8k.quantile(.95)
    b_.axhline(q95_r, color="#c0392b", ls="--", lw=1.1); b_.text(2.45, q95_r, f" train 정상 95 %", fontsize=8, color="#c0392b", va="bottom")
    b_.set_xticks(range(3), ["train", "val", "test"]); b_.set_ylabel("abn_002와 7.8–9.2 kHz 돌출 곡선 상관")
    b_.set_title("abn_002와 닮은 파일: train 029 · 006 · 010 (0.85–0.88)\nval · test 최대 0.53 = 정상 수준", fontsize=10.5)
    fig.suptitle("모델이 train에서 놓치는 유일한 고장 유형(abn_002)이 val · test에 없다 → 8.3k 규칙 없이 10+2로 확정", x=.01, ha="left", fontsize=11.5)
    fig.tight_layout()
    save(fig, "B3_놓치는유형_확인", "B3-1_abn002형_val_test에없음.png")
    vt = S2[S2.set != "train"]
    L(f"8.3k 봉우리(돌출 ≥ 0.75 · 폭 ≥ 150 Hz) val · test: " + (", ".join(f"{r.file}(K83 {r.K83:.1f})" for _, r in vt[vt.peak83 == 1].iterrows()) or "없음") + " — val_001은 K83 1.7 = 지속음(2초 내내 미끄러지는 음), 충격 아님")
    L(f"abn_002 상관(7.8–9.2 kHz) val · test 최대 {vt.r_8k.max():.3f} · train 정상 95 % {q95_r:.3f} · train 002형 029 · 006 · 010 = 0.85–0.88")
    L.write()

# %% X 개념 EDA (C 폴더): C1 = 신호 보는 법 한 장 (파형 · 포락선 · 스펙트로그램 · 구간 첨도), C2 = 4집단(train 정상 · 고장 · val · test) 분포, 판정 색 없음
if "X" in STAGES:
    Fx = F.set_index("file")
    # 개념 그림용 대표 파일: 그림에 나오는 지표 4개(구간 첨도 · 충격 수 · 충격 시간 비율 · 2–4 kHz 울림 비율)가
    # 모두 그 집단 중앙에 가까운 파일 (train 정상 MAD로 눈금 맞춘 거리 최소). 구간 첨도 하나로 고른 REP_N(nor_022)은 충격 수가 9개로 정상 중앙(4)과 멀어서 바꿈
    KC = ["A_segk", "D_nimp", "I_density", "H8_ring_2-4k"]
    sc_k = 1.4826 * (T.loc[T.y == 0, KC] - T.loc[T.y == 0, KC].median()).abs().median() + 1e-9

    def pick_multi(lab):
        D_ = T[(T.y == lab) & ~T.file.isin(["nor_059", "nor_065", "nor_116"])].set_index("file")[KC]   # 이상치 정상 3개(고주파 지속음) 제외
        return ((D_ - D_.median()) / sc_k).pow(2).sum(1).idxmin()
    C_N, C_A = pick_multi(0), pick_multi(1)

    # C1 신호 보는 법: 방법마다 그림 1장 (정상 | 고장 좌우, 같은 축)
    L = Log("C1_개념_신호보기")
    PAIR = ((C_N, NOR, "정상"), (C_A, ABN, "고장"))
    X_ = {n: hp10(SIG[n]) for n, _, _ in PAIR}
    WP = {n: whiten_parts(SIG[n]) for n, _, _ in PAIR}
    ENV = {n: np.abs(signal.hilbert(X_[n][m10.TR:-m10.TR])) for n, _, _ in PAIR}
    SPEC = {n: signal.spectrogram(X_[n], FS, window="hann", nperseg=512, noverlap=448) for n, _, _ in PAIR}

    def pair_fig(h=4.2, cbar=False):
        fig = plt.figure(figsize=(15, h))
        gs = fig.add_gridspec(1, 3 if cbar else 2, width_ratios=[1, 1, .025] if cbar else [1, 1], wspace=.08)
        axs = [fig.add_subplot(gs[0, j]) for j in range(2)]
        for a, (n, color, lab) in zip(axs, PAIR):
            a.set_title(f"{lab} {n}", fontsize=12.5, color=color, weight="bold", loc="center")
            a.set_xlim(0, 2); a.set_xlabel("시간 (s)")
        return fig, axs, (fig.add_subplot(gs[0, 2]) if cbar else None)

    # C1-1 파형
    fig, axs, _ = pair_fig()
    ylim_w = 1.05 * max(np.abs(v).max() for v in X_.values())
    for j, (a, (n, color, lab)) in enumerate(zip(axs, PAIR)):
        tpk = (WP[n][3] + m10.TR + m10.P) / FS
        a.plot(np.arange(len(X_[n])) / FS, X_[n], color=color, lw=.45)
        a.plot(tpk, np.full(len(tpk), ylim_w * .93), "v", color="#c0392b", ms=6)
        a.set_ylim(-ylim_w, ylim_w)
        a.text(.01, .04, f"충격 ▼ {len(tpk)}개 (백색화 8σ)", transform=a.transAxes, fontsize=9.5)
        if j == 0:
            a.set_ylabel("가속도 (g)")
    fig.suptitle("① 파형 — 언제 쳤나: 정상은 가끔 한두 번, 고장은 짧은 타격이 여러 번 (10 Hz 고역, 같은 세로축)", x=.01, ha="left", fontsize=12.5, y=1.02)
    save(fig, "C1_개념_신호보기", "C1-1_파형.png")
    # C1-2 포락선
    fig, axs, _ = pair_fig()
    ylim_e = 1.05 * max(v.max() for v in ENV.values())
    on_ = {}
    for j, (a, (n, color, lab)) in enumerate(zip(axs, PAIR)):
        env = ENV[n]; te = (np.arange(len(env)) + m10.TR) / FS
        thr = np.median(env) * 6
        on = np.convolve(env > thr, np.ones(250), "same") > 0
        on_[n] = on.mean()
        a.fill_between(te, 0, ylim_e, where=on, color="#f5c518", alpha=.35, lw=0)
        a.plot(te, env, color=color, lw=.6)
        a.axhline(thr, color="#c0392b", ls="--", lw=1)
        a.set_ylim(0, ylim_e)
        a.text(.01, .88, f"바탕(중앙값)의 6배를 넘은 시간 {on.mean() * 100:.1f} %", transform=a.transAxes, fontsize=9.5)
        if j == 0:
            a.set_ylabel("포락선 |Hilbert| (g)")
    fig.suptitle("② 포락선 — 얼마나 세게 · 자주 쳤나: 진폭의 윤곽선. 빨간 점선 = 바탕의 6배, 노란 띠 = 넘은 순간 ±5 ms", x=.01, ha="left", fontsize=12.5, y=1.02)
    save(fig, "C1_개념_신호보기", "C1-2_포락선.png")
    # C1-3 스펙트로그램
    fig, axs, cax = pair_fig(h=5.2, cbar=True)
    allS = np.concatenate([10 * np.log10(v[2] + 1e-20).ravel() for v in SPEC.values()])
    vmin_, vmax_ = np.percentile(allS, 20), np.percentile(allS, 99.95)
    for j, (a, (n, color, lab)) in enumerate(zip(axs, PAIR)):
        f_, t_, S_ = SPEC[n]
        im = a.pcolormesh(t_, f_ / 1000, 10 * np.log10(S_ + 1e-20), shading="gouraud", cmap="inferno", vmin=vmin_, vmax=vmax_, rasterized=True)
        a.set_ylim(0, 12.5)
        for lo, hi, c_ in ((2, 4, "#7fd3ff"), (6.5, 7.5, "#d9f0a3")):
            a.axhline(lo, color=c_, lw=.7, ls=":"); a.axhline(hi, color=c_, lw=.7, ls=":")
        if j == 0:
            a.set_ylabel("주파수 (kHz)")
            a.text(.01, 3, "2–4 kHz 연결부", color="#7fd3ff", fontsize=9, transform=a.get_yaxis_transform(), va="center")
            a.text(.01, 7, "6.5–7.5 kHz 본체 모드", color="#d9f0a3", fontsize=9, transform=a.get_yaxis_transform(), va="center")
        else:
            a.set_yticklabels([])
    cb = fig.colorbar(im, cax=cax); cb.set_label("파워 (dB)"); cb.outline.set_visible(False)
    fig.suptitle("③ 스펙트로그램 — 어느 주파수로 울었나: 타격 순간 세로줄, 정상은 본체 모드(약 7 kHz), 고장은 연결부 2–4 kHz까지 (20 ms 창, 같은 색 범위)", x=.01, ha="left", fontsize=12.5, y=1.02)
    save(fig, "C1_개념_신호보기", "C1-3_스펙트로그램.png")
    # C1-4 구간 첨도
    fig, axs, _ = pair_fig()
    ks_ = {}
    for j, (a, (n, color, lab)) in enumerate(zip(axs, PAIR)):
        xs2 = X_[n][m10.TR:-m10.TR]
        ks = stats.kurtosis(xs2[:len(xs2) // 2500 * 2500].reshape(-1, 2500), axis=1, fisher=False)
        ks_[n] = ks.mean()
        a.bar((np.arange(len(ks)) + .5) * .1, ks, width=.085, color=np.where(ks > 6, color, "#c9c9c9"))
        a.axhline(3, color=MUTED, ls=":", lw=1); a.text(1.99, 3, "정규 잡음 = 3", ha="right", va="bottom", fontsize=8.5, color=MUTED)
        a.set_yscale("log"); a.set_ylim(1.5, 60); a.set_yticks([2, 3, 5, 10, 20, 50])
        a.text(.01, .88, f"20구간 평균 {ks.mean():.1f}", transform=a.transAxes, fontsize=9.5)
        if j == 0:
            a.set_ylabel("첨도 (log 축)")
    fig.suptitle("④ 구간 첨도 — 얼마나 뾰족하게 튀나: 0.1초 구간마다 첨도. 타격이 있는 구간만 솟고(색), 고장은 그런 구간이 더 많다", x=.01, ha="left", fontsize=12.5, y=1.02)
    save(fig, "C1_개념_신호보기", "C1-4_구간첨도.png")
    for n, _, lab in PAIR:
        L(f"C1 {lab} {n}: 충격 {len(WP[n][3])}개 · 바탕 6배 넘은 시간 {on_[n] * 100:.1f} % · 구간 첨도 평균 {ks_[n]:.1f}")
    L("대표 파일 = 구간 첨도 · 충격 수 · 충격 시간 비율 · 2–4 kHz 울림 비율이 모두 집단 중앙에 가장 가까운 파일 (이상치 정상 059 · 065 · 116 제외, 손으로 고르지 않음)")
    L.write()

    # C2 4집단 분포 (판정 색 없음): 지표마다 그림 1장
    L = Log("C2_4집단_분포")
    GRP = [("train 정상", T[T.y == 0], NOR), ("train 고장", T[T.y == 1], ABN), ("val", Fx.loc[vn], VAL), ("test", Fx.loc[sn], "#555555")]
    IND = [("A_segk", "구간 첨도 · 전대역", "0.1초 구간 첨도의 평균 — 짧은 타격이 여러 구간에서 반복되면 커짐", np.exp, True),
           ("A_kurt", "첨도 · 전대역", "2초 전체의 첨도 — 큰 타격이 하나라도 있으면 커짐", np.exp, True),
           ("D_nimp", "충격 수 (개)", "백색화 신호에서 바탕의 8배를 넘은 봉우리 수", lambda v: np.round(np.exp(v)), False),
           ("I_density", "충격 시간 비율 (%)", "포락선이 바탕의 6배를 넘은 순간 ±5 ms가 2초 중 차지하는 비율", lambda v: np.where(np.exp(v) < 1e-5, 0, np.exp(v) * 100), False),
           ("H8_ring_2-4k", "2–4 kHz로 운 충격 비율", "충격마다 직후 8 ms의 가장 센 주파수가 2–4 kHz(연결부)인 비율", None, False),
           ("R_ring_25_58", "울림 에너지비 2–5 ÷ 5–8 kHz", "큰 충격 직후 울림이 연결부(2–5 kHz)와 본체(5–8 kHz) 중 어디에 몰렸나", np.exp, True),
           ("H13_share_2-4k", "에너지 몫 · 2–4 kHz (%)", "2초 전체 진동 에너지 중 2–4 kHz가 차지하는 비율", lambda v: 10 ** v * 100, True),
           ("SK_200_3k", "스펙트럼 첨도 · 0.2–3 kHz", "0.2–3 kHz 대역이 시간에 따라 가끔 크게 튀는 정도", None, True),
           # 사용자 11-29: 기여도 상위인데 처음 8개에서 빠졌던 피처 추가 (C2-9 ~ 13)
           ("R_ring_811_58", "울림 에너지비 8–11 ÷ 5–8 kHz", "큰 충격 직후 울림이 고차(8–11 kHz)와 본체(5–8 kHz) 중 어디에 몰렸나 · 기여도 3위", np.exp, True),
           ("b25_5_segk", "구간 첨도 · 2.5–5 kHz", "2.5–5 kHz 대역만 남긴 신호의 0.1초 구간 첨도 평균 · 기여도 1위", np.exp, True),
           ("D_segk", "구간 첨도 · 백색화", "울림을 지운(백색화) 신호의 0.1초 구간 첨도 평균 · 기여도 4위", np.exp, True),
           ("R_frac_2_5k", "2–5 kHz 울림 비율 · 큰 충격", "큰 충격 20개 중 직후 12 ms 최대 주파수가 2–5 kHz인 비율 · 기여도 5위", None, False),
           ("AR_resid", "정상 AR 예측 오차", "train 정상으로 만든 AR(40) 예측기가 이 파일을 얼마나 못 맞추나 · 기여도 8위", np.exp, True)]
    from matplotlib.ticker import FuncFormatter
    for i, (c, ttl, desc, tf, logy) in enumerate(IND, 1):
        fig, a = plt.subplots(figsize=(7.5, 5))
        rng = np.random.default_rng(3)
        vals_ = []
        for k, (nm, D_, color) in enumerate(GRP):
            v = D_[c].values.astype(float)
            v = tf(v) if tf else v
            if logy:
                v = np.clip(v, 1e-3, None)
            vals_.append(v)
            pv = np.log10(v) if logy else v
            vp = a.violinplot([pv], positions=[k], widths=.8, showextrema=False)
            for b in vp["bodies"]:
                b.set_facecolor(color); b.set_alpha(.25); b.set_edgecolor("none")
            a.scatter(k + rng.uniform(-.12, .12, len(pv)), pv, s=12, color=color, alpha=.8, lw=0)
            a.hlines(np.median(pv), k - .3, k + .3, color=INK, lw=2.2)
            a.text(k + .31, np.median(pv), f"{np.median(v):.3g}", ha="left", va="center", fontsize=9, color=INK, weight="bold")
        a.set_xticks(range(4), [f"{g[0]}\n({len(g[1])})" for g in GRP], fontsize=10)
        if logy:
            nice = np.array([.01, .03, .1, .3, 1, 3, 10, 30, 100, 300, 1000, 3000])
            lo_, hi_ = a.get_ylim()
            a.set_yticks(np.log10(nice[(np.log10(nice) >= lo_) & (np.log10(nice) <= hi_)]))
            a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{10 ** v:g}"))
            a.set_ylabel(f"{ttl} (log 축)")
        else:
            a.set_ylabel(ttl)
        a.grid(axis="y", alpha=.25)
        a.set_title(f"{ttl}\n{desc}", fontsize=10.5)
        fig.tight_layout()
        safe = ttl.split(" (")[0].replace(" · ", "_").replace(" ", "").replace("÷", "대").replace("–", "-")
        save(fig, "C2_4집단_분포", f"C2-{i}_{safe}.png")
        L(f"C2-{i} {c} ({ttl}) 중앙: " + " · ".join(f"{g[0]} {np.median(v):.4g}" for g, v in zip(GRP, vals_)))
    L("판정 색 없음: 집단 색 = train 정상 파랑 · train 고장 주황 · val 보라 · test 회색, 가로선 = 중앙값(숫자)")
    L.write()

print("done", sorted(STAGES))
