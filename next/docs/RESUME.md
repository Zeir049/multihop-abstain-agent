# 상태 (2026-12-05)

- 추출 출력 줄이기 실험은 끝났다.
  - E2가 conf1에서 확증 통과했고, 사용자가 채택했다(`docs/confirm_results.md` 7절).
  - 과제 제출 뒤의 새 기준 설계 이름은 **A2**(A + E2 추출)다.
  - 고정은 `baselines/A2.json`에 했다. 확인 명령:
    ```
    /root/vtool/.venv-port/bin/python /root/vtool/next/scripts/verify_baseline.py
    ```
  - A2 실행은 `run_next.py <세트> --cond E2 --workers 1`이다. 서버는 root로 띄운다(`scripts/start_server_s3.sh` 방식). 시스템 서비스 ollama는 `qwen2.5-7b-pinned`를 보지 못한다.
- 과제의 M(D), 동결 파일, 보고서, 기존 실행 기록은 그대로다.
- conf1은 사용한 세트다. 새 세트를 만들 때 dev4와 conf1을 제외 목록에 넣는다.
- 알려진 결함: 오기권 +6, 48토큰 잘림, 파싱 실패 시 재시도 없이 NONE, T4 시간 미측정.
  - 고친다면 A2의 새 변형으로 만들어, 새 개발 세트와 새 봉인 세트로 다시 확인한다.
