# LangGraph 이식 (D = M_final)

- `m_graph.py`: D를 LangGraph StateGraph로 옮겼다.
  - 노드: plan → search_step → (research → abstain) → extract → … → reader → final_check
  - 프롬프트, 파싱, 코드 검사는 `agent/m_proto.py`의 것을 그대로 가져다 쓴다.
- `backend.py`: Ollama(Colab용) 백엔드와 OpenAI 호환 백엔드(로컬 vLLM 서버, 이식 검증용)
  - **탐욕 디코딩을 고정한다.** vLLM 서버는 모델의 generation_config(repetition_penalty 1.05)를, Ollama는 repeat_penalty 1.1을 기본으로 붙인다. 연구 실행은 둘 다 쓰지 않았으므로 두 백엔드 모두 1.0으로 고정했다.
- `run_port.py`: 세트 하나를 실행해 채점 형식의 run 파일과 trace 파일을 쓰고, `--compare`로 동결 실행과 비교한다.
- 별도 가상환경 `/root/vtool/.venv-port`(langgraph 1.2.23, rank_bm25 0.2.2)를 쓴다. 동결된 vLLM 환경은 건드리지 않는다.

## 재현 확인 (2026-11-19, dev2 o0 100문항, 로컬 vLLM 서버)
| 항목 | 결과 |
|---|---|
| 동결 run과 같은 예측 | 97/100 |
| 같은 호출 수 | 100/100 |
| 이식본 점수 (답 가능 / 답할 수 없음 / 전체) | 9/50, 41/50, 50/100 |
| 동결 run 점수 | 9/50, 40/50, 49/100 |

- 남은 차이 3건은 서버 배치와 오프라인 배치의 수치 차이로 생긴 생성 차이다.
  - 판독기 출력만 다른 경우 2건
  - 단계 추출이 다른 경우 1건
- 반복 페널티를 고정하기 전에는 같은 예측이 78/100이었다(계획 단계부터 달랐다).

## 연구 실행(사전 등록 dev3 포함)의 반복 페널티는 1.0이었다
- 연구 실행은 모두 서버가 아니라 오프라인 `LLM.generate`로 돌렸다. 매 호출마다 `SamplingParams`를 직접 넘겼다(`common.make_llm`의 factory: temperature 0, seed 0).
- vLLM 0.8.5 소스 기준:
  - `SamplingParams.repetition_penalty`의 기본값은 1.0이다(`sampling_params.py:213`).
  - generation_config 기본값은 `sampling_params is None`일 때만 쓰인다(`entrypoints/llm.py:461-463`).
  - 반면 서버(`serving_chat.py`)는 generation_config에서 `default_sampling_params`를 만들어 적용한다. 1.05가 붙은 것은 이식 검증용 서버뿐이었다.
- 비교 대상 "동결본 9/40/49"는 다시 돌린 결과가 아니라 2026-11-16 21:48에 저장된 원래 출력(`agent/runs/dev2_o0/m3_research_qent_fc.jsonl`)이다.
- dev3 확인 실행 출력: `agent/runs/dev3/m3_research_qent_fc.jsonl`, 2026-11-16 22:31, sha256 db242804…
- 따라서 사전 등록 확인(dev3), 연구 실행, 이식본 모두 같은 탐욕 디코딩(반복 페널티 1.0)이다.

## 남은 일
1. P1(text ReAct, strict)과 완화 P1(soft)을 같은 방식으로 이식하고 재현 확인
2. Colab T4 + Ollama 노트북
   - 모델 태그와 양자화를 확정한다(Ollama의 qwen2.5:7b-instruct는 Q4_K_M이고, 연구 실행은 AWQ였다)
   - 이 차이로 점수가 달라질 수 있으므로, 공식 결과는 Colab에서 다시 잰 값을 쓴다
3. 평가 세트 3회 실행: 전부 기권, P1, 완화 P1, D, ablation(M_core, A 행)
