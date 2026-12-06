# 추출 단계 출력 줄이기 실험 계획 (실행 전 작성, 2026-12-03)

과제 제출물과 분리된 개선 실험이다. 코드와 기록은 모두 `/root/vtool/next/` 아래에 둔다. 동결 파일(`docs/freeze_2026-11-30.json`)은 고치지 않고, 필요한 것은 복사해서 쓴다.

## 1. 질문
추출 단계(문항 출력 토큰의 가장 큰 몫)의 출력을 줄이면, 정확도를 거의 잃지 않고 문항당 출력 토큰과 시간을 줄일 수 있는가?
- 기준 설계는 A(D + CoT 판독기)다. 추출 프롬프트(EXTRACT_SYS_V3)의 "문장 전체를 먼저 그대로 베낀다"가 출력의 대부분이다.
- 인용은 v2 → v3에서 오기권을 줄이려고 넣은 것이므로, 없애면 정확도가 떨어질 수 있다. 그것을 잰다.

## 2. 데이터
- 개발 세트 dev4: MuSiQue-Full train에서 300쌍(600문항), 5문항 묶음 120개, 홉 비율 156/92/52, 시드 5050, 묶음 접두어 W. 생성 방식은 `dev3/build_dev3.py`와 같다(동결된 `eval/build_eval.py`의 `build`, `load_pairs`를 그대로 import).
- 확증 세트 conf1: 같은 방법, 시드 6060, 접두어 C, dev4 문항을 뺀 뒤 추출. 해시만 기록하고 읽기 전용으로 봉인했다. **이번 작업에서는 돌리지 않는다.**
- 제외한 문항: 질문 문장이 겹치는 id, MuSiQue dev에 같은 질문이 있는 train 문항(설계용 세트와 평가 세트는 dev에서 뽑았으므로 이것으로 함께 막는다), dev2(o0/o1/o2, few-shot 풀), dev3, `port/checks/**`의 문항 파일에 있는 모든 id.
- 생성 기록: `next/docs/sets_build_report.json`, 누수 검사: `next/docs/leak_check.json` (평가 세트 파일은 열지 않았다).

| 세트 | items.jsonl sha256 | pools.jsonl sha256 |
|---|---|---|
| dev4 | `29a779f9b44fefa3cc0ba6635fc86294c97370a3a1bf86153f813f4f1239c6b5` | `023f6e82463186b1fd3d24eb6bc46eb75e6b7f91a99491b071597f41e1944791` |
| conf1 (봉인) | `7e50611687c2c7c01e923f61fbcc5ae96c764fd641f61867cbcd6511b4639d25` | `0f5386d0c61b0b941ff32d50fe88f433258eb72cedbebbab1259fe0e9c7016b3` |

## 3. 조건 (모두 A: reader="cot", qent, early abstain, final check는 D와 같음)
추출 노드만 바꾼다. 계획, 검색, 사슬 검사, research, 조기 기권, 판독기, 최종 검사는 그대로다.

| 조건 | 추출 프롬프트 | 최대 출력 토큰 | 형식 검사 | 실패 시 |
|---|---|---|---|---|
| E0 | EXTRACT_SYS_V3 그대로 | 200 | 인용이 그 문단(본문)에 있음 AND 답이 인용 안에 있음 (지금과 같음) | 1회 재호출 (지금과 같음) |
| E0rep | E0와 같음 | 200 | 같음 | 같음 |
| E1 짧은 인용 | V3에서 "문장 전체" 대신 "답을 포함하는 가장 짧은 구절(최대 12단어)"을 베끼게 함 | 96 | E0와 같음 (12단어 제한은 코드로 검사하지 않고, 길이만 기록) | 같음 |
| E2 인용 없음 | {para_idx, answer}만 받음 | 48 | 답이 그 문단(본문)에 그대로 있음 (정규화 후 포함) | 같음 |

- 재호출 규칙, "NONE" 처리, 두 번째 시도에서 문단이 유효하면 그 문단을 출처로 쓰는 규칙은 E0와 같다.
- E1 프롬프트 (V3와 다른 것은 셋째 줄과 JSON의 quote 설명뿐):
  ```
  You answer one sub-question of a larger question, using only the paragraphs. Each paragraph starts with its id in brackets.
  Use the main question only to understand what kind of answer the sub-question needs (for example a river, not a region).
  First copy, exactly, the shortest phrase (at most 12 words) from a paragraph that contains the answer to the sub-question. Then take the answer as a short span copied from that phrase.
  Always give your best answer from the paragraphs.
  Return only JSON: {"para_idx": <id>, "quote": "<copied phrase, at most 12 words>", "answer": "<span copied from the quote>"}
  ```
- E2 프롬프트:
  ```
  You answer one sub-question of a larger question, using only the paragraphs. Each paragraph starts with its id in brackets.
  Use the main question only to understand what kind of answer the sub-question needs (for example a river, not a region).
  Take the answer as a short span copied exactly from the paragraph that answers the sub-question.
  Always give your best answer from the paragraphs.
  Return only JSON: {"para_idx": <id>, "answer": "<span copied from that paragraph>"}
  ```
- 결과를 본 뒤 변형을 추가하면 "실행 후 추가"라고 표시하고, 통과 판정에는 넣지 않는다.

## 4. 실행 방법
- 코드: `next/m_graph_x.py` (= `port/m_graph.py` 복사 + 추출 스위치 `extract_mode` ∈ {v3, short, noquote}, `extract_max` + 추출 단계별 기록), `next/run_next.py` (= `port/run_port.py` 복사, 조건 E0/E1/E2만, 서명 검사 추가).
- 서명: 각 조건의 서명(그래프, 스위치 값, 프롬프트 sha256 앞 16자, extract_max)을 요약과 trace에 남기고, 실행 전에 기대값과 비교해 다르면 멈춘다. 문항마다 A의 동결 검사(`signature.check_item("A", …)`)도 그대로 돌린다.
- Ollama 0.40.18, 모델 qwen2.5-7b-pinned(Q4_K_M), `OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=8192`, workers 1, num_ctx 8192, temperature 0, seed 0, repeat_penalty 1.0, top_k 1 (동결 backend.py).
- 서버는 실행 시작 전에 한 번 띄우고, 네 조건을 **서버를 다시 띄우지 않고** 이어서 돌린다. 순서: E0 → E1 → E2 → E0rep.
  - E0rep을 마지막에 두는 이유: 다른 조건들을 사이에 둔 채 같은 서버에서 다시 돌린 차이를 잡음으로 보므로, 세션 안의 표류까지 포함한 보수적인 잡음 크기가 된다.
- 중간에 끊기면 같은 서버에서 이어 돌린다(문항 단위 재개). 서버가 죽거나 재시작이 필요하면 멈추고 보고한다.
- 입력 + 최대 출력이 8192를 넘는 호출이 있으면 보고한다.

## 5. 지표
- 정확도(채점 v2, `eval/scoring_v2.py`): 전체, 답 가능, 답할 수 없음, 오기권(답 가능에서 기권), 쌍 동시 정답, 홉별(2/3/4) 정답.
- E0 대비 짝 비교: 문항별 정답 여부로 나아짐/나빠짐 수와 정확 부호 검정(양측), 쌍 단위 bootstrap(쌍 id 300개 재추출, 10000회, 시드 0) 95% 구간. 전체, 답 가능, 답할 수 없음, 오기권. (기존 `port/analyze_dev3full.py`와 같은 방법)
- 비용: 문항당 출력 토큰, 입력 토큰(계산값), 호출 수, 시간(문항 지연 합/평균). 추출 단계만 따로(문항당, 추출 호출당 출력/입력 토큰, 추출 호출 수).
- 추출 단계 내부: 형식 검사 통과율(단계 기준, NONE 제외/포함 둘 다), 재시도 비율, JSON 파싱 실패 수(첫 시도/재시도), 최대 토큰에 닿은 호출 수, NONE 비율, 조기 기권 비율, 단계 답이 E0와 같은 비율(같은 문항·같은 단계 번호·같은 하위 질문인 단계끼리; 1단계는 하위 질문이 항상 같다), E1의 인용 길이(단어 수, 12단어 초과 비율).
- 잡음: E0와 E0rep의 예측 일치 수, 점수 차이, 짝 비교.

## 6. 통과 기준 (실행 전 고정)
한 변형이 아래 셋을 모두 만족하면 "통과"다.
1. 문항당 평균 출력 토큰(모든 호출 합)이 E0보다 30% 이상 적다.
2. 전체 정답 수가 E0보다 6문항(1%p)을 넘게 낮지 않다 (E0 − 변형 ≤ 6).
3. 답할 수 없음 정답 수가 E0보다 6문항을 넘게 낮지 않다.
- 통과한 변형이 여럿이면 출력 토큰이 가장 적은 것을 "후보"로 적는다. 통과한 것이 없으면 그대로 보고한다.
- 어느 경우에도 "채택"이라고 쓰지 않는다. 채택은 봉인한 conf1에서 한 번 확인한 뒤 정한다.
- E0rep과 E0의 차이가 6문항에 가까우면, 기준 2·3의 판정이 잡음 안에 있다는 것을 함께 적는다(판정 자체는 바꾸지 않는다).

## 7. 실행 전 예상 (dev3 A 기록에서, dev4 결과를 보기 전)
- dev3 A(Ollama, 순차)에서 출력 토큰의 몫: 계획 23%, 추출 56%, CoT 판독 21%. 추출 호출당 평균 출력 65토큰, 200에 닿은 호출 6/1548.
- 따라서 기준 1(전체 30% 감소)을 넘으려면 추출 출력이 약 54% 이상 줄어야 한다. E2는 넘을 것으로, E1은 경계 근처로 예상한다. 기준은 그대로 둔다.
- 추출 답이 바뀌면 이후 하위 질문, 사슬 검사, 조기 기권, 판독기에 들어가는 문단이 바뀌므로 호출 수와 다른 단계의 토큰도 달라질 수 있다. 전체 토큰으로 판정하는 이유다.

## 8. 실행 직전 기록 (2026-12-03 15:07 KST, dev4 결과를 보기 전)
- 추출 프롬프트 sha256 앞 16자 (`run_next.py`의 XSHA에 고정, 다르면 실행 전에 멈춘다):
  - E0 v3 `c4561e9c8ba0ba16` (dev3 A 동결 실행 서명과 같음), E1 short `1e958423f430d1ac`, E2 noquote `638848e72f132263`
  - 계획 `cd03651ebd37a6ee`, CoT 판독 `ae5e84d66ab01fa3` (세 조건 공통, 동결값과 같음)
- 코드 sha256: `m_graph_x.py` 58c15ea4…bd4af, `run_next.py` e0fbeca8…fd66d, `scripts/run_extract_seq.sh` 928ec3f7…cb2
- `port/m_graph.py`와의 차이는 추출 스위치, E1/E2 프롬프트, 추출 단계 기록 필드(x_attempts)뿐이다(diff 확인).
- 서버: 15:05:46 KST에 한 번 띄움(pid 364797, `runs/env.txt`). 각 조건 시작 전에 pid가 같은지 확인하고, 다르면 멈춘다.
- 동작 확인: dev3(이미 쓴 세트) 2쌍으로 세 조건이 서명·문항 검사를 통과하는지만 봤다(`runs/smoke/`, 결과에 넣지 않음). 프롬프트와 설정은 바꾸지 않았다.

## 9. 실행 후 추가 (2026-12-03, E0/E1/E2/E0rep 결과를 본 뒤 작성)
아래는 모두 **실행 후 추가**다. 6절의 통과 판정(E2 후보)은 바꾸지 않는다.

### 9.1 비교 기준 조건 P1-fix, D
- 표에 넣을 기준선으로 dev4에서 P1-fix와 D(= E0 추출 V3 + 저장 문단 판독기)를 돌린다. 동결 `port/run_port.py`를 고치지 않고 `--cond P1FIX`, `--cond D`로 실행하며, 출력만 `next/runs/`에 쓴다.
- E0~E2를 돌린 같은 서버 인스턴스(pid 364797)에서 이어서 돌린다. 순서는 P1FIX → D → E2b다. 정확도와 비용을 표에 넣는다. 통과 판정 대상은 아니다.

### 9.2 E2b: 인용 없음 + 답 6단어 이내
- 동기: E2에서 모델이 문장 전체를 answer에 베끼다 48토큰에서 잘렸다(84건). 답이 8단어를 넘는 단계도 49에서 141로 늘었다.
- E2와 다른 것은 프롬프트 셋째 줄과 JSON 설명뿐이다. 최대 토큰 48, 형식 검사("답이 그 문단에 그대로 있음"), 1회 재시도는 E2와 같다. 6단어 제한은 코드로 검사하지 않고 길이만 기록한다(E1의 12단어와 같은 방식).
  ```
  You answer one sub-question of a larger question, using only the paragraphs. Each paragraph starts with its id in brackets.
  Use the main question only to understand what kind of answer the sub-question needs (for example a river, not a region).
  Take the answer as the shortest span (at most 6 words) copied exactly from the paragraph that answers the sub-question. Do not copy a whole sentence.
  Always give your best answer from the paragraphs.
  Return only JSON: {"para_idx": <id>, "answer": "<span of at most 6 words copied from that paragraph>"}
  ```
- 판정: 6절과 같은 세 기준을 E0와 비교해 적용한다. 다만 결과를 본 뒤 만든 변형이므로 "실행 후 추가, 통과"처럼 표시한다. dev4에서 E2b와 E2 중 하나를 고르는 일은 dev4에 맞춘 선택이 되므로, 확증 계획에서 그 점을 따로 다룬다.

### 9.3 실행 직전 기록 (2026-12-03 18:38:53 KST)
- E2b 추출 프롬프트 sha256 앞 16자 `6a65d5337687ba73` (run_next.py XSHA에 고정). E0/E1/E2 해시는 그대로다.
- 코드 sha256:
  - 184c4026869f7866d3d85f352c8c479c3e039b2cfe5d274c676f9362cd1d8a7f  m_graph_x.py
  - 6169669f3d663708fdad13867abfc613232cce14d84e6b78464e6a0dba174110  run_next.py
  - d10ba034c9706c61a4242ae22961e9dcc0ec09bfd14f34550f083b512f3238de  scripts/run_posthoc_seq.sh
- 서버 pid 364797 (E0~E0rep와 같은 인스턴스), 현재 pid 364797
- E2b 동작 확인: dev3 2쌍(runs/smoke/), 결과에 넣지 않음.

### 9.4 확증 후보를 고르는 규칙 (E2b 결과를 보기 전, 2026-12-03 18:41:59 KST 작성)
- 확증 세트에서는 E0와 **변형 하나만** 비교한다. 다중 비교로 유의수준을 나누면 이미 낮은 검정력이 더 떨어지기 때문이다.
- 후보는 6절 규칙 그대로 정한다: dev4에서 세 기준을 통과한 변형 중 문항당 출력 토큰이 가장 적은 것.
  - E2b는 실행 후 추가이지만 같은 기준으로 후보가 될 수 있다. dev4에 맞춘 선택이라는 점은 확증 세트가 걸러 준다. 확증 세트는 이 선택과 무관하게 봉인되어 있다.
  - E2b가 통과하지 못하면 후보는 E2다.
- 이 규칙은 E2b 실행이 끝나기 전에 적었다. 진행 기록은 runs/progress.log에 있다.

### 9.5 중단과 세션 2 (2026-12-03 19:05 KST)
- 사용자 요청(PC 종료)으로 세션 1을 멈췄다. P1-fix는 600/600 끝났고, D는 39/600에서 멈췄으며, E2b는 시작하지 않았다. **E2b 결과는 아무것도 보지 않았다.**
- D 부분 기록은 지우지 않고 runs/aborted_2026-12-03_s1/로 옮겼다. 결과에는 쓰지 않는다.
- 세션 1 서버(pid 364797)는 PC 종료로 사라진다. 서버를 다시 띄우면 예측이 조금 달라질 수 있으므로, 세션 2는 새 서버 하나에서 **E0 → P1FIX → D → E2b**를 이어서 다시 돌린다(scripts/run_session2.sh, 출력 runs/dev4_s2_*).
  - E2b의 판정(6절 기준)은 같은 세션의 E0_s2와 비교한다.
  - 표의 P1-fix와 D는 세션 2 값을 쓴다. 세션 1의 P1-fix(runs/dev4_P1FIX*)는 참고로만 남긴다.
  - E0_s2와 세션 1 E0의 차이는 "서버를 다시 띄웠을 때의 차이"로 보고한다.
  - 세션 1의 E1·E2 판정과 9.4의 후보 규칙은 그대로다. E2b와 E2를 비교할 때 세션이 다르다는 점(서버 간 차이)을 함께 적는다.

### 9.6 세션 2 시작 기록 (2026-12-03 21:15 KST, PC 재부팅 뒤)
- 동결 확인 `unchanged since freeze`. conf1은 읽기 전용 그대로다.
- 코드 sha256은 9.3과 같다(`m_graph_x.py` 184c4026…8a7f, `run_next.py` 61696…4110). 세션 2 스크립트 `scripts/run_session2.sh`는 d17e9448…078d다.
- 세션 1 이후 코드와 설정은 바꾸지 않았다. 바뀐 것은 서버 인스턴스뿐이다(재부팅).

### 9.7 세션 2 종료 기록 (2026-12-03 23:51 KST)
- 서버 pid 27428 하나에서 E0 → P1FIX → D → E2b 모두 600/600, 재시작·재개 없음. E0_s2는 세션 1 E0와 예측·호출·토큰 600/600 같았다. P1-fix는 506/600만 같았다(결과 문서 9.1).
- E2b는 6절 기준 불통과(−14, 답할 수 없음 −8). 9.4 규칙에 따라 확증 후보는 E2 그대로다.
- 확증 계획은 `docs/confirm_plan.md` (conf1을 열기 전에 작성). 주 판정 안(A/B)은 사용자가 정한다.

### 9.8 E2 서버 간 재현 확인 (실행 후 추가, 2026-12-04 시작 전 기록)
- 사용자 지시: 주 판정은 확증 계획의 안 A로 정했다. 그 전에 세션 2 서버(pid 27428, 재시작 없음)에서 dev4 E2를 다시 돌려 세션 1 E2(`runs/dev4_E2.jsonl`)와 예측이 같은지 확인한다.
- 실행: `scripts/run_e2_recheck.sh`, 출력 `runs/dev4_s2_E2*`. 코드와 프롬프트는 9.3과 같다(E2 추출 `638848e72f132263`).
- 이 결과로 E2 판정이나 후보를 바꾸지 않는다. 확증 계획의 허용폭 해석에 참고로만 적는다.

### 9.9 중단 (2026-12-04 00:21 KST)
- 사용자 요청(PC 종료)으로 E2 재현 확인을 81/600에서 멈췄다. 부분 기록은 `runs/aborted_2026-12-04_s2/`에 있고, 결과를 보지 않았으며 쓰지 않는다.
- 멈출 때 파일을 옮기는 패턴이 E2b 결과 파일까지 함께 옮겼다. 바로 되돌렸고 내용은 바뀌지 않았다(600/600, 호출 2202줄).
- 다음 세션: 새 서버(세션 3, `scripts/start_server_s3.sh`) → dev4 E2 재현 확인(`scripts/run_e2_recheck.sh`, `runs/dev4_s3_E2*`) → confirm_plan 6절 기록 → 해시 기록 → 같은 서버에서 conf1 네 조건(`scripts/run_conf1.sh`).
- conf1은 열지 않았다.

### 9.10 세션 3: E2 서버 간 재현 확인 결과 (2026-12-05)
- 새 서버(세션 3, pid 26399, `scripts/start_server_s3.sh`)를 띄웠다. 띄우기 전에 시스템 서비스 ollama가 떠 있어서 스크립트가 내리고 다시 띄웠다. 설정은 `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_CONTEXT_LENGTH=8192`로 확인했다.
- dev4 E2(`runs/dev4_s3_E2*`)는 세션 1 E2와 예측, 호출 수, 문항별 출력 토큰이 모두 600/600 같았다.
- 다음 단계: confirm_plan 해시를 기록하고, 같은 서버에서 conf1 네 조건을 돌린다.

### 9.11 conf1 확증 실행 (2026-12-05 11:04~13:40 KST)
- confirm_plan(sha256 `a0ea0fa0…200e`)을 봉인한 뒤 conf1을 열었다. 세션 3 서버(pid 26399)에서 E0 → E2 → D → P1-fix를 모두 600/600 돌렸고, 재시작·재개는 없었다.
- 판정(`scripts/confirm_judge.py`): **확증 통과**. 결과는 `docs/confirm_results.md`에 있다.
  - 전체 정답 E2 − E0 = +4, 구간 [−5, +13]
  - 출력 토큰 −42.4%, 시간 −37.1%
  - 답할 수 없음 +5

### 9.12 채택과 고정 (2026-12-05, 사용자 결정)
- 사용자가 E2 채택을 결정했다. 범위는 과제 제출 뒤의 새 기준 설계 **A2**(A + E2 추출)다. 과제의 M(D)과 동결 파일은 그대로 둔다.
- 고정: `next/baselines/A2.json` (sha256 1716e8d6…d424), 확인 `scripts/verify_baseline.py`. `m_graph_x.py`, `run_next.py`, `A2.json`은 읽기 전용이다.
- 알려진 결함 네 가지(오기권 +6, 48토큰 잘림, 파싱 실패 처리, T4 시간 미측정)는 `docs/confirm_results.md` 7절에 있다.
- 서버: 세션 3 서버는 WSL 재시작(14:46)으로 이미 사라졌다. 시스템 서비스 ollama는 active다(14:48).
