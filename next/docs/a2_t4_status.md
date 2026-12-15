# A2 T4 재현 실행: 진행 상태 (2026-12-13 19:45 KST)

- 계획: `a2_t4_plan.md` (sha256 `7a126a6280ffb7f7996761a9b8181931423d759301669129dce3d820420d1b17`, 실행 전에 봉인)
- **Colab 실행: 아직 안 함.** Claude가 Colab을 직접 열 수 없었다(내장 브라우저에 Google 로그인과 파일 올리기 기능이 없음,
  Chrome 확장은 연결되지 않음, 묶음 14 MB가 확장의 올리기 한도 10 MB를 넘음). 사용자가 따라 할 순서는 `next/colab_a2/README.md`에 있다.
- 기한: 세션 1을 2026-12-15 23:59 (KST)까지 끝내지 못하면 멈춘다(계획 9절).
- 묶음: `next/colab_a2/a2_t4_bundle.zip`, sha256 `b80e07d0786367b50154ca9b1dc78cae99f7b5c07fe750339f0fea3c445aa106` (파일 41개, 평가 세트 없음)

## 로컬 빈 트리 확인 (2026-12-13 19:33~19:43, `next/scripts/local_dry_a2.sh`)
- `/root/vtool`을 tmpfs로 덮고 묶음만 풀어 돌렸다. 빠진 파일이 있으면 여기서 실패한다. 서버는 세션마다 새로 띄웠다.
- 장비: RTX 3060, Ollama 0.40.18, `qwen2.5-7b-pinned` GGUF `2bada8a7…3730`. MODE=dry (dev3 첫 쌍, 조건마다 2문항)

| 세션 | 조건과 서명 id (기대값과 같음) | 세션 확인 | 끝 잘림 판독 |
|---|---|---|---|
| 1 | P1FIX `50aba2909e0245f4`, E2 `11fc3992c72a5b55` | 로컬 기준과 37/40 (36 이상, 통과) | 0줄, OK |
| 2 | D `3f2d605d87ac0be8` | 세션 1과 40/40 | 0줄, OK |
| 3 | E0 `955ebcd3bbd4140d` | 세션 1과 40/40 | 0줄, OK |

- 멈춤 경로: 같은 빈 트리에서 `MODE=conf1 PHASE=pre`를 RTX 3060에서 돌렸다. 환경 확인이 `gpu_is_t4`로 멈췄다(종료 1).
  세션 확인과 conf1 실행 파일은 생기지 않았다.
- 세션 1의 세션 확인이 37/40이다. 2026-11-30의 로컬 확인은 39/40이었다. 둘 다 36 이상이다. Colab에서도 같은 기준(`port/session_check.py`)을 쓴다.
- 기록: `next/colab_a2/dry_local/`

## 작업 전후 확인
- 전: `a2_t4_checks_before.txt` — `unchanged since freeze`, `A2: OK, all pinned hashes match`
- 후: `a2_t4_checks_after.txt` — 같음. 읽기 전용 세 파일의 해시도 그대로다.

## 다음
1. 사용자가 README대로 세션 1 → 2 → 3을 돌리고 결과 zip을 `next/runs_t4/download/`에 둔다.
2. 풀어서 `next/runs_t4/`에 정리하고, `next/scripts/analyze_a2_t4.py`를 돌린다.
   - 이 스크립트는 로컬 conf1 기록끼리 비교하는 자체 시험에서 `confirm_results.md`의 숫자를 그대로 냈다
     (E2 − E0 +4 [−5, +13], 13/9, p=0.52; E2 48토큰 99건 중 JSON 깨짐 84, 파싱 실패 91, 조기 기권 333).
3. `a2_t4_results.md`에 계획 10절 (가)~(바)를 쓴다.

## 2026-12-14: notebook cell 10 fix (display only)
- Session 1 cell 10 raised FileNotFoundError on its last print: it read `next/runs_t4/session_check_a2s1.json`,
  but `port/session_check.py` writes `port/runs/session_check_s<label>.json` (= `session_check_sa2s1.json`), and the
  `cp` in run_a2_session.sh looked for the wrong name (silently). The session check itself ran; its result is in port/runs.
- Fixed only the notebook's print path (make_notebook_a2.py → colab_a2.ipynb sha 87845dc2…3b07). Bundle unchanged (b80e07d0…a106).

## 2026-12-14: session 1 done and analysed
- Session 1 (P1FIX → E2) ran 2026-12-13 21:42–00:21 KST on Tesla T4, no disconnect, all checks OK, 0 calls over 8192.
- Zips in next/runs_t4/download/ (sha in zips_sha256.txt); results unzipped into next/runs_t4/, port/runs files kept in next/runs_t4/port_runs/.
- Results: next/docs/a2_t4_results.md / .json. Checks after: next/docs/a2_t4_checks_after_s1.txt (all OK).
- Left: session 2 (D), session 3 (E0), by 2026-12-15 23:59 KST, with the fixed colab_a2.ipynb (87845dc2…3b07).

## 2026-12-14: session 2 done and analysed
- Session 2 (D) ran 13:46–15:31 KST on Tesla T4 (account A), session check 40/40 vs session 1, all checks OK, 0 calls over 8192.
- Results doc updated (D filled). Checks after: next/docs/a2_t4_checks_after_s2.txt (all OK).
- Left: session 3 (E0) on account B, by 2026-12-15 23:59 KST (first try got a CPU runtime and stopped at cell 1).

## 2026-12-14: session 3 first try stopped (truncation rule start), cause found
- 16:09 KST: session 3 pre stopped at the truncation rule (start): 2 probe-size truncation lines in the server log, 1 probe run recorded.
- Cause: session 3 was started in session 2's runtime, not a new one. The results zip (download/a2_t4_results_s3_try1.zip, sha 6bd0b89e…98e6)
  holds session 2's files too, and the appended server log has session 2's probe line (04:46 UTC, line 348) plus session 3's (07:09 UTC).
- Nothing ran past the check (no session check, no E0). Session 2's files in that zip are byte-identical to the ones already stored.
- Try-1 files stay only in download/unz_results_s3_try1/ (record); not copied into runs_t4/. Session 3 to be redone on a fresh runtime, no setting changed.

## 2026-12-14: session 3 not done on T4; E0 replaced by local values (user decision)
- Tries 2 and 3 (new runtimes, two accounts) both lost the runtime during cell 9; then usage limit / no GPU.
- User decided to use local E0 values instead (plan section 9 says not to); recorded as a deviation in a2_t4_results.md, E0 labelled local everywhere.
- Final checks: next/docs/a2_t4_checks_final.txt. Work finished.

## 2026-12-15: session 3 done on T4 (E0), local substitution withdrawn
- Try 4 on a fresh runtime: 13:53–15:47 KST, Tesla T4, session check 40/40 vs session 1, all checks OK, 0 calls over 8192, signature 955ebcd3bbd4140d.
- Zip download/a2_t4_results_s3.zip (sha 3ee60f33…c430) unzipped to download/unz_results_s3/; files copied into runs_t4/ and port_runs/ (no file overwritten).
- analyze_a2_t4.py rerun; P1FIX/E2/D values unchanged. E0 T4 329/600 (local 323); E2 − E0 on T4 +1 [−7, +9], 10/9, p = 1.0.
- a2_t4_results.md now uses T4 E0 everywhere; the 12-14 local substitution is recorded as withdrawn.
