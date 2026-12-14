# A2 T4 재현 실행: 사용자가 따라 할 순서

계획: `next/docs/a2_t4_plan.md` (sha256 `7a126a62…1b17`, `next/docs/a2_t4_plan.sha256`).
Claude는 이번 작업에서 Colab을 직접 열 수 없었다(내장 브라우저에 Google 로그인이 없고 파일 올리기 기능이 없음,
Chrome 확장은 연결되어 있지 않음, 묶음 14 MB가 확장의 올리기 한도 10 MB를 넘음). 그래서 실행은 아래 순서대로 사용자가 한다.

**기한: 세션 1을 2026-12-15 23:59 (KST)까지 끝내지 못하면 멈춘다.** 설정을 바꾸거나 문항 수를 줄여서 끝내지 않는다.

## 0. 준비 (Windows에서)
올릴 파일 두 개를 WSL에서 꺼낸다. 탐색기 주소창에 아래를 넣으면 된다.
- `\\wsl.localhost\Ubuntu-22.04\root\vtool\next\colab_a2\colab_a2.ipynb` (노트북)
- `\\wsl.localhost\Ubuntu-22.04\root\vtool\next\colab_a2\a2_t4_bundle.zip` (묶음)
  - sha256은 `a2_t4_bundle.sha256`에 있다. 노트북 셀 2가 Colab에서 다시 계산해 기록한다.

## 1. 세션 1 (필수): P1FIX → E2(= A2), 약 2시간 25분
1. https://colab.research.google.com 에서 **파일 → 노트북 업로드**로 `colab_a2.ipynb`를 연다.
2. **런타임 → 런타임 유형 변경 → T4 GPU**. (T4가 아니면 셀 1이 멈춘다. 그대로 두고 나중에 다시 시도한다.)
3. 셀 1의 `SESSION = "1"`을 확인한다. **바꿀 셀은 이것뿐이다.**
4. **런타임 → 모두 실행**.
   - 셀 2에서 `a2_t4_bundle.zip`을 고른다.
   - 셀 3은 세션 1에서 아무것도 묻지 않는다.
5. 셀 9가 조건 하나가 끝날 때마다 zip을 내려받는다: `a2_t4_s1_P1FIX.zip`, `a2_t4_s1_E2.zip`.
   브라우저가 여러 파일 내려받기를 물으면 허용한다.
6. 셀 11이 `a2_t4_results_s1.zip`을 내려받는다. **이 파일은 세션 2·3이 기준으로 쓴다. 다른 곳에 한 벌 더 둔다.**
7. 화면에서 볼 것 (셀 출력에 다 남고, 결과 zip에도 들어 있다):
   - 셀 1: `Tesla T4`
   - 셀 5: `ollama version is 0.40.18`
   - 셀 8: `unchanged since freeze`, `env check OK`, `A2: OK, all pinned hashes match`, `session a2s1: same pred NN/40`, `100% GPU`
   - 셀 9: 조건마다 `"signature_ok": true`, `"calls_over_8192": 0`
   - 셀 10: `truncation rule (end): 0 ... OK`, `SESSION_DONE a2s1`

## 2. 세션 2 (권장): D, 약 1시간 50분
- **새 런타임**에서 시작한다(런타임 → 런타임 연결 해제 및 삭제 후 다시 연결). 세션 1과 동시에 돌리지 않는다.
- 셀 1에서 `SESSION = "2"`.
- 셀 3에서 세션 1 결과 zip 안의 `next/runs_t4/session_check_a2s1_D.jsonl`과 `next/runs_t4/session_env_a2s1.txt`를 올린다.
  (먼저 `a2_t4_results_s1.zip`을 PC에서 풀어 둔다.)
- 내려받는 파일: `a2_t4_s2_D.zip`, `a2_t4_results_s2.zip`.

## 3. 세션 3 (선택): E0(= A), 약 2시간 15분
- 세션 2와 같다. 셀 1에서 `SESSION = "3"`. 셀 3에 같은 두 파일을 올린다.
- 내려받는 파일: `a2_t4_s3_E0.zip`, `a2_t4_results_s3.zip`.

## 4. 멈췄을 때
- 셀이 `STOP`을 내면 **아무것도 고치지 않는다.** 셀 11을 실행해 결과 zip을 내려받고 그대로 넘긴다.
- **끊겼는데 파일이 남아 있을 때**(커널만 다시 시작됨. 왼쪽 파일 창에 `/root/vtool`이 그대로 있음):
  셀 1부터 다시 모두 실행한다. 묶음도 다시 올린다. 끝난 문항은 건너뛰고 이어 간다.
- **새 기계가 잡혔을 때**(파일이 없어짐): 그 세션을 처음부터 다시 한다.
  이미 내려받은 그 세션의 조건 zip은 쓰지 않는다(기록으로만 둔다). 다시 시작한 횟수와 이유를 메모해 둔다.

## 5. 결과 넘기기
내려받은 zip을 모두 WSL로 옮긴다(예: `\\wsl.localhost\Ubuntu-22.04\root\vtool\next\runs_t4\download\`에 복사).
그 뒤 Claude에게 "A2 T4 결과 받았다"고 알리면 아래를 한다.
```
cd /root/vtool/next/runs_t4 && for z in download/a2_t4_results_s*.zip; do unzip -o -q "$z" -d "unz_$(basename $z .zip)"; done
```
- 결과는 `next/runs_t4/`에 정리한다(`conf1_<조건>.*`, 세션 로그, 묶음 sha, 서버 로그).
- 분석: `/root/vtool/.venv-port/bin/python /root/vtool/next/scripts/analyze_a2_t4.py` → `next/docs/a2_t4_results.json`
- 결과 문서 `next/docs/a2_t4_results.md`를 쓴다(계획 10절의 (가)~(바)).

## 파일
| 파일 | 하는 일 |
|---|---|
| `make_bundle_a2.sh` | 묶음 만들기. 평가 세트가 들어가면 묶음을 지우고 멈춘다 |
| `a2_t4_bundle.zip`, `.sha256`, `_files.txt` | 묶음, sha256, 파일 목록(41개) |
| `run_a2_session.sh` | 세션 하나: 동결 확인 → 해시 → 환경 → 잘림(시작) → 세션 확인 → 조건 → 잘림(끝) |
| `env_check_a2.py` | T4, Ollama 판, GGUF 층, 코드 해시 확인(다르면 멈춤), 매니페스트(기록만) |
| `cond_report_a2.py` | 조건이 끝날 때: 서명, 호출마다 입력+최대 출력 ≤ 8192, 문항 수 확인 |
| `make_notebook_a2.py` → `colab_a2.ipynb` | 노트북 |
| `dry_local/` | 로컬 빈 트리 확인 기록(`next/scripts/local_dry_a2.sh`) |
