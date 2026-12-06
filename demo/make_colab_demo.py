"""Build port/colab/colab_demo.ipynb (presentation demo on Colab T4) and demo/demo_bundle.zip.

Cells 2, 4, 5, 6 are copied verbatim from port/colab/colab_session.ipynb (read only, not changed); cells 7-10 of that
notebook (checks, session run, cost table, download) are not used.
  python demo/make_colab_demo.py
"""
import json
import os
import zipfile

ROOT = os.environ.get("VTOOL_ROOT", "/root/vtool")
SRC = f"{ROOT}/port/colab/colab_session.ipynb"
OUT = f"{ROOT}/port/colab/colab_demo.ipynb"
BUNDLE = f"{ROOT}/demo/demo_bundle.zip"
BUNDLE_FILES = ["demo/demo.py", "demo/pairs.txt", "demo/expected_signatures.json"]


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(True)}


def make_bundle():
    with zipfile.ZipFile(BUNDLE, "w", zipfile.ZIP_DEFLATED) as z:
        for f in BUNDLE_FILES:                       # fixed timestamp -> same bytes when the files did not change
            info = zipfile.ZipInfo(f, date_time=(2026, 12, 6, 0, 0, 0))
            info.compress_type, info.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
            z.writestr(info, open(f"{ROOT}/{f}", "rb").read())


def main():
    make_bundle()
    src = json.load(open(SRC, encoding="utf-8"))
    cells = src["cells"]
    take = {}
    for c in cells:
        s = "".join(c["source"])
        for n in (2, 4, 5, 6):
            if s.startswith(f"# {n}. "):
                take[n] = s
    assert sorted(take) == [2, 4, 5, 6], sorted(take)
    pairs = [l.strip() for l in open(f"{ROOT}/demo/pairs.txt", encoding="utf-8") if l.strip()]
    succ, fail = pairs[0], pairs[3]
    nb_cells = [
        md("# 발표 시연: Colab T4 + Ollama (qwen2.5-7b-pinned)\n"
           "- 런타임: **GPU (T4)**. 위에서부터 차례로 실행합니다. 2번 셀에서 `vtool_port_bundle.zip` 과 `demo_bundle.zip` 두 개를 올립니다.\n"
           "- 2, 4, 5, 6번 셀은 평가 세션 노트북(`colab_session.ipynb`)의 셀을 그대로 가져온 것입니다.\n"
           f"- 시연 쌍: 성공 예시 `{succ}`, 실패 예시 `{fail}` (고른 규칙과 기록: `demo/demo_examples.md`).\n"
           "- 런타임이 끊기면 저장된 출력을 그대로 보여 주면 됩니다."),
        code('# 1. GPU 확인\nimport time; _t0 = time.time()\n'
             'SESSION = "demo"   # cells 2 and 6 (copied from colab_session.ipynb) use SESSION in file names\n'
             "!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv"),
        code(take[2]),
        code("# 2b. 시연 묶음 -> /root/vtool/demo  (upload demo_bundle.zip)\n"
             "up2 = files.upload()\n"
             "!cd /root/vtool && unzip -o -q /content/demo_bundle.zip && sha256sum /content/demo_bundle.zip && cat demo/pairs.txt"),
        code(take[4]),
        code(take[5]),
        code(take[6]),
        code("# 7. 동결 확인 (평가에 쓴 코드 그대로인지)\n!cd /root/vtool && python port/freeze.py --verify docs/freeze_2026-11-30.json"),
        code("# 8. 준비 호출 1회 (모델을 메모리에 올림)\n"
             "!cd /root/vtool && python demo/demo.py --warmup\n"
             'print(f"1번 셀부터 준비 호출까지 {(time.time() - _t0) / 60:.1f}분 (올리기·설치·모델 내려받기 포함)")'),
        code(f"# 9. 성공 예시 — P1-fix (텍스트 ReAct)\n!cd /root/vtool && python demo/demo.py --pair {succ} --cond P1FIX"),
        code(f"# 10. 성공 예시 — D (계획·단계별 검색·사슬 검사)\n!cd /root/vtool && python demo/demo.py --pair {succ} --cond D"),
        code(f"# 11. 실패 예시 — D (답 가능판에서 기권)\n!cd /root/vtool && python demo/demo.py --pair {fail} --cond D"),
    ]
    nb = {"cells": nb_cells, "metadata": src["metadata"], "nbformat": src.get("nbformat", 4),
          "nbformat_minor": src.get("nbformat_minor", 0)}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print("wrote", OUT, "and", BUNDLE)


if __name__ == "__main__":
    main()
