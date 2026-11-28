# 7. 코드

- 필요: Python 3.10 이상, numpy · scipy · pandas · scikit-learn · joblib (확인한 버전: numpy 2.2.6 · scipy 1.15.3 · pandas 2.3.3 · scikit-learn 1.7.2)
- 입력: 학습 폴더 = `normal/` · `abnormal/` 하위 폴더 (정상 120 · 고장 30), 예측 폴더 = csv 파일들 (하위 폴더도 찾음)

## 모델 — [모델_10p2.py](모델_10p2.py)

```
# 판정 → 제출 CSV (file,label) + _상세.csv          (8코어 약 80초)
python 모델_10p2.py 예측 <train 폴더> <val 폴더>  submission_val_10p2.csv
python 모델_10p2.py 예측 <train 폴더> <test 폴더> submission_test_10p2.csv

# 같은 분할 20회 중첩 교차검증 → <출력 폴더>/summary.json · prob_p2.npy   (8코어 약 19분)
python 모델_10p2.py <train 폴더> <출력 폴더> 20 p2
```

- 마지막 인자 `cfg` 로 비교 구성도 돌릴 수 있음: `base` = 32개 중 10개 · `new` = 35개(+H8 · H13 · H3) 중 10개 · `p2` = 이 모델 (기본)
- 피처 계산 · 배깅 · RF 설정 · 임계값 규칙 · 분할 · 시드는 `팀원공유_최종/7_코드/최종모델.py` 와 같고, 바뀐 곳은 맨 위 설명에 적어 둠 (8.3k 규칙 없음 · H8 · H13 추가 · H8 보정 p0 를 `prep` 에서 학습 정상으로 계산)

| 부분 | 함수 |
|---|---|
| 데이터 읽기 | `load_train` · `load_folder` · `read_signal` |
| 전처리 · 피처 (파일마다 독립) | `features` (끝부분 "새 피처") · `build_X` · `tables` |
| 학습 파일로만 정하는 값 | `prep` (AR 잔차 · 결측 · H8 p0) · `select` · `threshold` |
| 구성 · 배깅 | `config` · `bag` (`forced` = 항상 붙이는 피처) |
| 학습 → 판정 | `fit_predict` · `run_predict` |
| 교차검증 | `run` |

## 뷰어 만들기
```
# 1) 뷰어 데이터: train 150개로 학습 → val · test 판정 + 파일별 기여도 (약 3분)
python 뷰어_데이터.py <train 폴더> ../4_모델비교/근거/cv_10p2 p2 ../4_모델비교/근거/cv_32vs35 ^
    val=<val 폴더>,../4_모델비교/근거/기존최종_val_상세.csv  test=<test 폴더>,../4_모델비교/근거/기존최종_test_상세.csv
# 2) HTML (피처 이름 · 기존 최종의 파일별 틀린 횟수는 기존 RF뷰어.html 에서 가져옴)
python 뷰어_만들기.py ../4_모델비교/근거/cv_10p2 ../../팀원공유_최종/RF뷰어.html ../모델뷰어.html
```
- [분석.py](분석.py) — `summary.json` → 짝 비교 표 · 틀리는 파일 · 선택 빈도 (`결과.md`): `python 분석.py <cv_10p2 폴더> p2 <cv_32vs35 폴더>`
- [뷰어_템플릿.html](뷰어_템플릿.html) — 뷰어 화면 코드 (데이터 자리 `__DATA__`)

## 확인한 것
- 제출 CSV(`예측` 모드)와 뷰어의 val · test 판정 · 확률이 **파일마다 같음**
- 파일별 기여도: 출발점 + 피처 기여 합 = 확률 (오차 1e-15), RF `predict_proba` 평균과도 같음
- val 판정은 교차검증 때 쓴 실험 코드로 따로 판정한 결과와 같음 (고장 17, 같은 파일)
- 교차검증 결과(0.929 ± 0.017)는 실험 코드로 낸 것이고, `모델_10p2.py` 는 그 실험 코드에 `예측` 모드와 설명만 더한 것입니다(교차검증 부분은 이 파일로 다시 돌리지 않음).
