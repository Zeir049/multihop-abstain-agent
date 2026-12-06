# 발표 시연 예시 (2026-12-08 발표용)

## 1. 고르는 규칙 (기록을 보기 전에 적음, 2026-12-06)

- 자료: dev3 (`dev3/items.jsonl`, `dev3/pools.jsonl`) 만. 평가 세트(`eval/eval_set/`)는 열지 않는다.
- 기록 (모델을 새로 돌리지 않음, 모두 `port/runs/`):
  - D 3회: `dev3full_local_D.jsonl`, `dev3full_local_D_rep.jsonl`, `dev3full_local_Dconfirm.jsonl`
  - P1-fix 2회: `dev3full_local_P1FIX.jsonl`, `dev3full_local_P1FIX_rep.jsonl`
  - 단계 기록은 같은 이름의 `_trace.jsonl` (예시 설명용으로만 읽음)
- 채점: `eval/scoring_v2.py` 의 `score_item` 을 그대로 불러 쓴다. 문항이 "맞음" = `em == 1`.
  (답 불가판은 기권 `unanswerable` 이 정답.)
- 쌍 = 같은 id 의 답 가능판(answerable=true)과 답 불가판(answerable=false) 두 문항.
- **성공 예시**: D 가 3회 모두 쌍의 두 문항을 다 맞혔고, P1-fix 가 2회 모두 두 문항 중 하나 이상을 틀린 쌍.
  2홉(`hop == 2`)을 먼저 놓고 그 안에서 쌍 id 정렬 순, 그다음 2홉이 아닌 쌍을 id 정렬 순으로 이어 붙인 목록에서
  앞에서 3개.
- **실패 예시**: D 가 3회 모두 답 가능판에서 기권(`is_abstain(pred)`)한 쌍을 id 정렬 순으로 늘어놓고 첫 번째 1개.
- 교체 규칙: 로컬에서 P1FIX, D 를 각각 3번씩 돌려 3번의 결과(두 문항의 예측)가 같지 않은 쌍은 빼고,
  같은 목록의 다음 순번으로 바꾼다. 바꾼 사실은 아래 4절에 적는다.
- 녹화(2분 안): 성공 예시 1번 쌍을 P1FIX → 같은 쌍을 D → 실패 예시를 D.
  성공 예시 2, 3번은 현장 시연(Colab) 예비용.

선택 스크립트: `demo/select_examples.py` (기록만 읽음, 결과는 `demo/selected_pairs.json`).

## 2. 고른 결과 (2026-12-06, 위 규칙 그대로)

- 전체 쌍 300개.
- 성공 예시 후보 **38쌍** (그중 2홉 26쌍). 순서상 앞 3개:
  1. `2hop__125955_516176` (녹화·시연 주 예시)
  2. `2hop__128368_704711` (예비)
  3. `2hop__128598_11441` (예비)
  - 다음 순번(교체용): `2hop__131572_77060`, `2hop__144203_126070`, `2hop__146069_63766`
- 실패 예시 후보 **164쌍**. 첫 번째: `2hop__100274_14948`
  - 다음 순번(교체용): `2hop__103162_48335`, `2hop__103724_90561`
- 시연에 쓰는 id 목록: `demo/pairs.txt` (1~3줄 성공, 4줄 실패).

### 각 실행의 예측 (A = 답 가능판, U = 답 불가판)

| 쌍 (정답) | 실행 | A | U |
|---|---|---|---|
| `2hop__125955_516176` (Claudia Mori) | D / D_rep / Dconfirm | Claudia Mori / Claudia Mori / Claudia Mori | unanswerable ×3 |
| | P1FIX / P1FIX_rep | unanswerable / unanswerable | unanswerable / unanswerable |
| `2hop__128368_704711` (Robert Ludlum) | D / D_rep / Dconfirm | Robert Ludlum ×3 | unanswerable ×3 |
| | P1FIX / P1FIX_rep | unanswerable / Michael Connelly | unanswerable / Louis L'Amour |
| `2hop__128598_11441` (15,848) | D / D_rep / Dconfirm | 15,848 ×3 | unanswerable ×3 |
| | P1FIX / P1FIX_rep | unanswerable / unanswerable | unanswerable / unanswerable |
| `2hop__100274_14948` (south of 60° S) | D / D_rep / Dconfirm | unanswerable ×3 | unanswerable ×3 |
| | P1FIX / P1FIX_rep | unanswerable / unanswerable | unanswerable / unanswerable |

(전체 예측은 `demo/selected_pairs.json` 의 `preds`.)

## 3. 무엇을 보여 주는가 (단계 기록에서)

- 성공 `2hop__125955_516176` "Who is the spouse of the director of Yuppi du?"
  - P1-fix: 한 번 검색해 [40] Yuppi du 문단을 받고도 답 가능판에서 바로 `unanswerable` → 답 가능판 오답.
  - D: 계획 2단계 → 1단계 [40]에서 Adriano Celentano 추출 → 2단계 검색어에 넣어 [30] Claudia Mori 문단 →
    사슬 검사 통과 → 읽기 Claudia Mori → 최종 검사 통과. 답 불가판은 1단계 NONE → 2단계 사슬 끊김 → 기권.
  - 주의(발표 때 물어보면): 2단계 추출 답이 실제로는 "Adriano Celentano"(인용은 [30])로 틀리게 나오지만,
    읽기 단계가 인용 문단 [40, 30]에서 Claudia Mori 를 맞힌다. 평가 기록(Dconfirm)도 같다.
- 실패 `2hop__100274_14948` (답 가능판): 계획이 3단계로 흐트러지고(3단계에 "Europe"),
  읽기가 [81]만 보고 "70°S" → 최종 검사(답과 다리 답이 한 문단에 함께 나와야 함)에서 실패 → 기권.

## 4. 로컬 반복 확인과 교체 (RTX 3060, Ollama 0.40.18, qwen2.5-7b-pinned, 2026-12-06)

- 4쌍 × {P1FIX, D} × 3회. 기록 `demo/logs/repeat_final.jsonl` (최종 demo.py), 앞선 같은 확인 `demo/logs/repeat_local.jsonl`.
- 8개 조합 모두 3회 예측이 같았다 → **교체한 쌍 없음.**
- 로컬 결과는 평가 기록과도 같다: D 4쌍 모두 3회 기록과 같은 예측. P1FIX 는 4쌍 모두 A, U 둘 다 unanswerable
  (= 첫 번째 기록 `dev3full_local_P1FIX`; `_rep` 은 `2hop__128368_704711` 에서 달랐음).
- 서명 id: D `3f2d605d87ac0be8`, P1FIX `50aba2909e0245f4` (평가 세션 요약의 값과 같음, `demo/expected_signatures.json`).

## 5. Colab T4 확인 (2026-12-06, Tesla T4 15360 MiB, Ollama 0.40.18, transformers 5.24.0)

- `port/colab/colab_demo.ipynb` 을 처음부터 끝까지 실행. 동결 확인 `unchanged since freeze`,
  묶음 sha256 `8969c7f4…37c4`, `demo_bundle.zip` `24a642ec…7626`.
- 준비: 준비 호출 150.4초(첫 모델 적재), 1번 셀부터 준비 호출까지 6.3분 (올리기·설치·모델 내려받기 포함).
- 시연 셀(9~11) 4회 실행(첫 실행 + 3회 반복). 4회 모두 예측과 중간 단계가 같았다.

| 셀 | A | U | 쌍 시간(4회) |
|---|---|---|---|
| P1FIX `2hop__125955_516176` | unanswerable (오답) | unanswerable (정답) | 4.9 / 5.3 / 5.7 / 5.6초 |
| D `2hop__125955_516176` | Claudia Mori (정답) | unanswerable (정답) | 7.7 / 7.0 / 7.1 / 6.8초 |
| D `2hop__100274_14948` | unanswerable (오답) | unanswerable (정답) | 17.2 / 18.5 / 19.7 / 19.3초 |

- 최종 예측은 로컬·평가 기록과 같다. **중간 단계는 로컬(RTX 3060)과 다르다**:
  - 성공 쌍 D 2단계 추출이 T4에서는 "Claudia Mori"(로컬은 "Adriano Celentano").
  - 실패 쌍: 답 가능판 계획이 T4는 2단계(로컬 3단계), 읽기 답 75°S(로컬 70°S)로 최종 검사 실패.
    답 불가판은 T4에서 3단계 계획, 3단계에서 사슬 끊김(로컬은 2단계 계획, 2단계에서 끊김).
  - 그래서 백업 영상(로컬)과 현장 화면(T4)의 중간 줄은 다를 수 있다. 결과(정답/기권)는 같다.
- 저장한 노트북은 4번째 실행의 출력을 담는다. Colab 계정 이름·id(`executionInfo.user`)만 지웠다.
