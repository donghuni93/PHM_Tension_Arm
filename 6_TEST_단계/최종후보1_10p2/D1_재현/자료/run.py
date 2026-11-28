# %% D1 판정 재현 — 최종 후보(모델 10+2)를 이 PC에서 다시 돌려 팀 제출 사본과 파일마다 비교 (11-28)
# 질문: 같은 코드 · 같은 데이터로 val · test 판정 · 확률 · 임계값이 그대로 나오나
# 방법: 자료/7_코드/모델_10p2.py 의 run_predict(train → val, train → test)를 그대로 부르고, 자료/6_최종·제출/제출/*_상세.csv 와 비교
# 출력: 이 폴더의 재현_val_상세.csv · 재현_test_상세.csv · 결과.md (UTF-8)
import importlib.util
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "src").is_dir())          # src/ 가 있는 상위 폴더 = 프로젝트 루트
CAND = HERE.parents[1] / "자료"                                         # 최종후보1_10p2/자료
spec = importlib.util.spec_from_file_location("m10p2", CAND / "7_코드" / "모델_10p2.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

TRAIN = ROOT / "data" / "TeamProject_train_변경"
NEW = {"val": ROOT / "data" / "TeamProject_val" / "val", "test": ROOT / "data" / "TeamProject_test" / "test"}
TEAM = {k: CAND / "6_최종·제출" / "제출" / f"submission_{k}_10p2_상세.csv" for k in NEW}

# %% 다시 돌리기
lines = ["# D1 결과 (자동 생성)", ""]
import sklearn, numpy, scipy  # noqa: E401
lines.append(f"- 환경: scikit-learn {sklearn.__version__} · numpy {numpy.__version__} · scipy {scipy.__version__} · pandas {pd.__version__} "
             "(팀: 1.7.2 · 2.2.6 · 1.15.3 · 2.3.3)")
for k, folder in NEW.items():
    out = HERE / f"재현_{k}.csv"
    t0 = time.time()
    m.run_predict(str(TRAIN), str(folder), str(out), "p2")
    mine = pd.read_csv(HERE / f"재현_{k}_상세.csv", encoding="utf-8-sig")
    team = pd.read_csv(TEAM[k], encoding="utf-8-sig")
    j = team.merge(mine, on="file", suffixes=("_팀", "_재현"), how="outer", indicator=True)
    diff_lab = j[j.label_팀 != j.label_재현]
    dprob = (j.prob_팀 - j.prob_재현).abs()
    lines += ["", f"## {k} ({len(mine)}개, {time.time() - t0:.0f}초)",
              f"- 파일 이름 일치: {int((j._merge == 'both').sum())} / {len(j)}",
              f"- 임계값: 팀 {team.threshold.iloc[0]} · 재현 {mine.threshold.iloc[0]}",
              f"- 고장 수: 팀 {int(team.label.sum())} · 재현 {int(mine.label.sum())}",
              f"- 판정이 다른 파일: {len(diff_lab)}개 " + (", ".join(diff_lab.file) if len(diff_lab) else ""),
              f"- 확률 차이 |팀 − 재현|: 최대 {dprob.max():.4f} · 평균 {dprob.mean():.4f} · 0.0001 넘는 파일 {int((dprob > 1e-4).sum())}개"]
    big = j.assign(d=dprob).sort_values("d", ascending=False).head(8)
    lines += ["", "| 파일 | 팀 확률 | 재현 확률 | 차이 | 팀 판정 | 재현 판정 |", "|---|---|---|---|---|---|"]
    lines += [f"| {r.file} | {r.prob_팀:.4f} | {r.prob_재현:.4f} | {r.d:.4f} | {r.label_팀} | {r.label_재현} |" for r in big.itertuples()]

(HERE / "결과.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("done")
