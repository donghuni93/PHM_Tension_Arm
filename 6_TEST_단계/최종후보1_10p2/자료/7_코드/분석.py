"""exp_h3.py 결과(summary.json) → 짝 비교 표 · 틀리는 파일 · 피처 선택 빈도 → 결과.md"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

d = Path(sys.argv[1])
S = json.loads((d / "summary.json").read_text(encoding="utf-8"))
names, y = S["names"], np.array(S["y"])
if len(sys.argv) > 3:                                   # 분석.py <결과 폴더> <구성> <기준선 결과 폴더>
    S["base"] = json.loads((Path(sys.argv[3]) / "summary.json").read_text(encoding="utf-8"))["base"]
    S["new"] = S[sys.argv[2]]
b, n = S["base"], S["new"]
reps = len(b["f2"])
NAME = {"p2": "10개 선택 + H8 · H13 고정 (12개)"}.get(sys.argv[2] if len(sys.argv) > 3 else "new", "+ H8 · H13 · H3 (35개 중 10개)")
L = [f"# 8.3k 규칙 제거 · RF 배깅 {NAME} (train 150개, 같은 분할 20회 중첩 CV)", ""]
L += ["| 구성 | F2 (평균 ± 표준편차) | 놓친 고장 / 회 | 오경보 / 회 | 임계값 평균 |", "|---|---|---|---|---|"]
L.append("| 참고: RF 배깅 + 8.3k (최종, 기존 기록) | 0.956 ± 0.020 | 0.65 | 4.15 | — |")
for lab, s in (("RF 배깅, 규칙 없음 (기존 피처 32개)", b), (f"**RF 배깅, 규칙 없음 · {NAME}**", n)):
    L.append(f"| {lab} | {np.mean(s['f2']):.3f} ± {np.std(s['f2'], ddof=1):.3f} | {np.mean(s['miss']):.2f} | {np.mean(s['fa']):.2f} | {np.mean(s['thr']):.3f} |")
diff = np.array(n["f2"]) - np.array(b["f2"])
up, eq, dn = int((diff > 1e-9).sum()), int((np.abs(diff) <= 1e-9).sum()), int((diff < -1e-9).sum())
p = binomtest(up, up + dn).pvalue if up + dn else 1.0
L += ["", f"**짝 비교 (새 피처 − 기존)**: F2 {diff.mean():+.3f} · 좋아짐/같음/나빠짐 {up}/{eq}/{dn} · 부호 검정 p = {p:.3f}", ""]
L += ["반복별 F2", "", "| 반복 | " + " | ".join(str(r) for r in range(reps)) + " |", "|---" * (reps + 1) + "|"]
for lab, s in (("기존", b), ("새", n)):
    L.append(f"| {lab} | " + " | ".join(f"{v:.3f}" for v in s["f2"]) + " |")
L += ["", "## 틀리는 파일 (20회 중 틀린 횟수, 둘 중 하나라도 1회 이상)", "", "| 파일 | 실제 | 기존 | 새 피처 | 변화 |", "|---|---|---|---|---|"]
wb, wn = np.array(b["wrong"]), np.array(n["wrong"])
idx = sorted([i for i in range(len(y)) if wb[i] or wn[i]], key=lambda i: (-y[i], -(wb[i] + wn[i])))
for i in idx:
    ch = "좋아짐" if wn[i] < wb[i] else ("나빠짐" if wn[i] > wb[i] else "같음")
    L.append(f"| {names[i]} | {'고장' if y[i] else '정상'} | {wb[i]} | {wn[i]} | {ch} |")
L += ["", "## 피처 선택 빈도 (배깅 1000번 중 뽑힌 비율)", "", "| 피처 | 기존 | 새 피처 |", "|---|---|---|"]
keys = sorted(set(b["sel"]) | set(n["sel"]), key=lambda k: -(n["sel"].get(k, 0)))
for k in keys:
    L.append(f"| {'**' + k + '**' if k.startswith('H') else k} | {b['sel'].get(k, 0):.2f} | {n['sel'].get(k, 0):.2f} |")
(d / "결과.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
