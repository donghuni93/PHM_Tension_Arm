"""뷰어_템플릿.html + 결과/뷰어_데이터.json (+ 기존 RF뷰어.html 의 피처 이름 · 기존 최종 틀린 횟수) → 수정본/새모델뷰어.html

사용: python 뷰어_만들기.py <결과 폴더> <기존 RF뷰어.html> <출력 html>
"""
import json
import sys
from pathlib import Path

res, old_html, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
D = json.loads((res / "뷰어_데이터.json").read_text(encoding="utf-8"))

t = old_html.read_text(encoding="utf-8")
tag = '<script id="data" type="application/json">'
s = t.index(tag) + len(tag)
O = json.loads(t[s:t.index("</script>", s)])

labels = {c["key"]: {"label": c["label"], "group": c["group"], "desc": c.get("desc", "")} for c in O["cand"]}
labels.update({
    "H8_ring_2-4k": {"label": "충격 직후 2–4 kHz 울림 비율 (보정)", "group": "울림",
                     "desc": "충격마다 직후 8 ms 의 주 울림 주파수가 2–4 kHz 인 비율. 충격이 적은 파일은 학습 정상 비율 쪽으로 당김 (새로 추가)"},
    "H13_share_2-4k": {"label": "2–4 kHz 에너지 비중 (1–11 kHz 중, log)", "group": "울림",
                       "desc": "파일 전체 2초의 1–11 kHz 진동 에너지 중 2–4 kHz 몫 (새로 추가)"},
    "H3_kurt_1-2k": {"label": "1–2 kHz 첨도 (log)", "group": "충격", "desc": "1–2 kHz 대역 파형의 첨도 (비교 실험용, 이 모델에선 안 씀)"},
})
D["labels"] = labels

# 학습 파일 이름: nor_001 → N001, abn_001 → A001 (기존 뷰어와 같은 이름, 같은 순서)
for f in D["train"]:
    f["name"] = ("N" if f["name"].startswith("nor") else "A") + f["name"].split("_")[1]
onames = [f["name"] for f in O["files"]]
assert onames == [f["name"] for f in D["train"]], "기존 뷰어와 학습 파일 순서가 다름"
D["old_wrong"] = [f["wrong_rf83"] for f in O["files"]]       # 최종(RF 배깅 + 8.3k)의 20회 중 틀린 횟수. wrong_final 은 'AE 안전망(보류)' 열이라 아님
D["ref_final"] = {"f2": 0.956, "sd": 0.020, "miss": 0.65, "fa": 4.15}       # 최종모델.py 검증 재현값 (README 기록)

js = json.dumps(D, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
html = (Path(__file__).parent / "뷰어_템플릿.html").read_text(encoding="utf-8").replace("__DATA__", js)
out.write_text(html, encoding="utf-8")
print(f"저장 {out} ({out.stat().st_size / 1e6:.1f} MB)")
