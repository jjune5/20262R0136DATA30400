"""검증이 끝난 제출 CSV를 한 번만 업로드하고 Kaggle 공개 점수를 기록한다."""
import argparse
import csv
import fcntl
from getpass import getpass
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time


ROOT = Path(__file__).resolve().parent
RANKING = ROOT / "outputs" / "ranking"
HISTORY = ROOT / "outputs" / "kaggle"
COMPETITION = "big-data-analysis-final-project-1"
FILENAME = "2023250160_final.csv"
TOKEN = Path.home() / "SageMaker" / ".data304-kaggle" / "credentials" / "access_token"


def cli_path():
    configured = os.environ.get("KAGGLE_CLI")
    if configured:
        return configured
    dedicated = Path.home() / "SageMaker" / ".data304-kaggle" / "bin" / "kaggle"
    return str(dedicated) if dedicated.exists() else shutil.which("kaggle") or "kaggle"


def credential_env(token=None):
    env = os.environ.copy()
    if token:
        env["KAGGLE_API_TOKEN"] = token
    elif "KAGGLE_API_TOKEN" not in env and TOKEN.is_file():
        env["KAGGLE_API_TOKEN"] = TOKEN.read_text().strip()
    return env


def submissions(cli, env=None):
    run = subprocess.run([cli, "competitions", "submissions", COMPETITION, "-v", "-q", "--page-size", "200"],
                         check=True, stdout=subprocess.PIPE, text=True, env=credential_env() if env is None else env)
    # 일부 CLI 버전은 CSV 앞에 안내 문구를 출력한다.
    lines = run.stdout.splitlines(keepends=True)
    for index, line in enumerate(lines):
        fields = next(csv.reader([line]))
        if {"description", "status", "publicScore"} <= set(fields):
            return list(csv.DictReader(io.StringIO("".join(lines[index:]))))
    if not run.stdout.strip() or "No submissions found" in run.stdout:
        return []
    raise RuntimeError("Kaggle 제출 목록의 CSV 열을 읽을 수 없습니다.")


def enable_auto_submit():
    cli = cli_path()
    try:
        submissions(cli)
    except subprocess.CalledProcessError:
        print("Kaggle API 설정에서 발급한 토큰을 입력하세요.")
        print("대회 접근 확인 후 이 노트북의 개인 파일에 저장합니다:", TOKEN)
        token = getpass("Kaggle token (hidden): ").strip()
        if not token:
            raise SystemExit("토큰 입력을 취소했습니다.")
        submissions(cli, credential_env(token))
        TOKEN.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=TOKEN.parent, delete=False) as f:
            f.write(token + "\n")
            temp = f.name
        os.replace(temp, TOKEN)
    HISTORY.mkdir(parents=True, exist_ok=True)
    (HISTORY / "enabled").touch()
    print("Kaggle 연결 완료. 다음 학습부터 검증된 새 CSV를 자동 제출합니다.")


def write_record(path, record):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(record, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
        temp = f.name
    os.replace(temp, path)


def score_selected(retry_unconfirmed=False):
    audit = json.loads((RANKING / "comparison.json").read_text())
    payload = (RANKING / "selected" / FILENAME).read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != audit["sha256"]["selected"]:
        raise RuntimeError("선택한 CSV가 검증 후 바뀌었습니다. 평가를 다시 실행하세요.")
    HISTORY.mkdir(parents=True, exist_ok=True)
    receipt = HISTORY / (digest + ".json")
    with (HISTORY / "submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with (ROOT / "kaggle_manual_scores.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                if row["sha256"] == digest:
                    print("이미 제출함 |", row["method"], "| Public Score", row["public_score"])
                    return
        record = json.loads(receipt.read_text()) if receipt.exists() else {}
        if record.get("status") == "COMPLETE" and record.get("public_score"):
            print("이미 제출함 |", record["method"], "| Public Score", record["public_score"])
            return
        cli = cli_path()
        tag = "sha256=" + digest
        message = f"{audit['method']} | {tag}"
        rows = submissions(cli)  # 권한 및 대회 접근을 업로드 전에 확인한다.
        def matching(history):
            return next((row for row in history if row["description"].rstrip().endswith(tag)), None)
        row = matching(rows)
        if not record or (retry_unconfirmed and row is None and record.get("status") == "uploading"):
            record = {"competition": COMPETITION, "method": audit["method"], "sha256": digest, "status": "uploading"}
            write_record(receipt, record)
            if row is None:
                # 업로드 도중 다른 실행이 예측 파일을 교체해도 검증한 바이트를 보낸다.
                with tempfile.TemporaryDirectory(dir=HISTORY) as folder:
                    snapshot = Path(folder) / FILENAME
                    snapshot.write_bytes(payload)
                    subprocess.run([cli, "competitions", "submit", COMPETITION, "-f",
                                    str(snapshot), "-m", message], check=True, env=credential_env())
                    record["status"] = "submitted"
                    write_record(receipt, record)
        deadline = time.monotonic() + 600
        while True:
            if row:
                status = row["status"].upper().split(".")[-1]
                record.update(status=status, ref=row.get("ref", ""), public_score=row["publicScore"])
                write_record(receipt, record)
                if status == "COMPLETE" and row["publicScore"]:
                    print(record["method"], "| Public Score", row["publicScore"], "|", receipt)
                    return
                if status in {"ERROR", "FAILED", "CANCELLED", "CANCELED"}:
                    raise RuntimeError(f"Kaggle 채점 상태 {status}. {receipt}")
            if time.monotonic() >= deadline:
                raise RuntimeError(f"채점 미확인. 같은 명령으로 다시 조회하세요. 업로드 결과가 불명확하고 "
                                   f"Kaggle 내역에도 없을 때만 --retry-unconfirmed를 사용하세요. {receipt}")
            time.sleep(10)
            row = matching(submissions(cli))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retry-unconfirmed", action="store_true", help="목록에서 확인되지 않은 중단된 업로드만 다시 시도한다.")
    parser.add_argument("--login", action="store_true", help="Kaggle 계정을 연결하고 자동 제출을 켠다.")
    args = parser.parse_args()
    if args.login:
        enable_auto_submit()
    else:
        score_selected(args.retry_unconfirmed)
