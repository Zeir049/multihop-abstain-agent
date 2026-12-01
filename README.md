# multihop-abstain-agent

MuSiQue-Full 다단계 질의응답에서 "더 찾을지, 포기할지"를 모델의 자기 판단 대신 코드 검사(근거 사슬 연결 검사)로 정하는 LangGraph 에이전트.
고정 모델 Qwen2.5-7B-Instruct 4-bit(Ollama)를 쓰고, 학습은 하지 않는다.

- 제출용 보고서: [docs/report_submission.md](docs/report_submission.md) (생성: `port/make_submission.py`, 틀: `docs/report_submission.tmpl.md`)
- 실행 환경과 사용법: [port/README.md](port/README.md)
- 설계 그래프: `port/m_graph.py`, 검사 함수와 프롬프트: `agent/m_proto.py`
- 평가 세트: `eval/eval_set/` (생성 때 고정한 `eval/SHA256SUMS`로 확인), 실행 기록: `port/runs/`, `t4_eval_runs/`
- 동결 확인: `python port/freeze.py --verify docs/freeze_2026-11-30.json`

저장소에 넣지 않은 것: 모델 가중치(`models/`), 가상환경, MuSiQue 원본 파일과 외부 코드(`ext/`), Ollama 서버 로그.
MuSiQue 원본은 [MuSiQue 저장소](https://github.com/StonyBrookNLP/musique)에서 받아 `ext/musique/`에 둔다.
