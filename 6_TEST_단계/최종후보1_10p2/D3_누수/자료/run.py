# %% D3 누수 점검 — 새 파일(test)을 망가뜨려도 학습 쪽에서 정하는 값이 그대로인가 (11-28)
# 질문: prep(AR 계수 · 결측 대체 · H8 p0) · select(피처 선택) · threshold(임계값)가 학습 파일만으로 정해지나
# 방법: run_predict와 같은 순서(train 150 + test 40을 한 표로 합침)로 두 번 돌린다
#   A = 원래 test 피처 · B = test 행의 피처 · 자기상관을 무작위 값과 NaN으로 바꿈
#   → 학습 행의 prep 결과 · 임계값 · 뽑기마다 고른 피처가 A와 B에서 똑같으면 test 정보가 학습에 새지 않는다
# 출력: 이 폴더의 결과.md (UTF-8)
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "src").is_dir())
CAND = HERE.parents[1] / "자료"
spec = importlib.util.spec_from_file_location("m10p2", CAND / "7_코드" / "모델_10p2.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

# %% 피처 (run_predict와 같은 순서)
Xt, y, tn = m.load_train(str(ROOT / "data" / "TeamProject_train_변경"))
Xn, names = m.load_folder(str(ROOT / "data" / "TeamProject_test" / "test"))
A, ACa = m.tables(Xt, tn)
B, ACb = m.tables(Xn, names)
X = pd.concat([A, B], ignore_index=True)
AC = np.vstack([ACa, ACb])
yall = np.r_[y, np.zeros(len(names), int)]
tr, te = np.arange(len(y)), np.arange(len(y), len(y) + len(names))
pairs = list(StratifiedKFold(5, shuffle=True, random_state=0).split(tr, y))

# %% B: test 행을 망가뜨림 (값은 무작위 · 일부 NaN · 자기상관도 무작위)
rng = np.random.default_rng(0)
Xb = X.copy()
for c in Xb.columns:
    v = rng.normal(X[c].mean() if X[c].notna().any() else 0, 10 * (X[c].std() if X[c].notna().sum() > 1 else 1), len(te))
    v[rng.random(len(te)) < 0.3] = np.nan
    if c in ("_h8k", "_h8n"):
        v = rng.integers(0, 50, len(te)).astype(float)
    Xb.loc[te, c] = v
ACb_bad = AC.copy()
ACb_bad[te] = rng.normal(0, 1, ACb_bad[te].shape)
ACb_bad[te, 0] = 1.0

# %% 비교 1: prep 결과(학습 행)
pa, pb = m.prep(X, AC, yall, tr), m.prep(Xb, ACb_bad, yall, tr)
cols = list(pa.columns)
d_prep = np.nanmax(np.abs(pa.iloc[tr][cols].to_numpy(float) - pb.iloc[tr][cols].to_numpy(float)))
nan_tr = int(pb.iloc[tr][cols].isna().sum().sum())

# %% 비교 2: fit_predict 전체(임계값 · 뽑기마다 고른 피처)
ra = m.fit_predict(X, AC, yall, tr, pairs, te, 777, "p2")
rb = m.fit_predict(Xb, ACb_bad, yall, tr, pairs, te, 777, "p2")
same_sel = ra[3] == rb[3]

lines = ["# D3 결과 (자동 생성)", "",
         "| 확인 | A(원래 test) | B(망가뜨린 test) | 같은가 |", "|---|---|---|---|",
         f"| 학습 150행 prep 결과(AR_resid · 결측 대체 · H8 보정 포함 {len(cols)}열) 최대 차이 | — | — | {'예' if d_prep == 0 else '아니오'} (최대 |차이| {d_prep:.3g}) |",
         f"| 학습 행에 남은 NaN | 0 | {nan_tr} | {'예' if nan_tr == 0 else '아니오'} |",
         f"| 임계값 | {ra[1]:.4f} | {rb[1]:.4f} | {'예' if ra[1] == rb[1] else '아니오'} |",
         f"| 뽑기 10번에서 고른 피처 | — | — | {'예' if same_sel else '아니오'} |",
         f"| test 판정 고장 수 | {int(ra[2].sum())} | {int(rb[2].sum())} | (B는 값이 망가져 달라지는 게 정상) |",
         "", "## 뽑기 10번에서 고른 피처 (A)", ""]
lines += [f"- 뽑기 {i + 1}: " + ", ".join(fe) for i, fe in enumerate(ra[3])]
(HERE / "결과.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("done")
