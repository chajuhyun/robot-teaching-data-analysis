"""팀원의 모델 결과 CSV 3개를 MySQL(10_model_tables.sql 의 테이블)에 적재한다. 읽기만 하고 팀원 코드는 실행하지 않는다.

사용:  python load_model_outputs.py --dry-run   (DB 없이 파일·컬럼·행 수·키 중복만 점검)
       python load_model_outputs.py             (적재. 세 테이블을 비우고 다시 넣는다)
접속 정보는 ingest.py 와 같은 환경변수(MYSQL_HOST, MYSQL_PORT, MYSQL_USER, MYSQL_PWD, MYSQL_DB)."""
import argparse, os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "robotics-project-main", "robotics-project-main", "output", "model_runs")

# 테이블, CSV 경로, 컬럼 순서(테이블 컬럼과 같다), 키, 기대 행 수
JOBS = [
    ("model_predictions", os.path.join("20261105_algorithms_v3", "oof_predictions.csv"),
     ["model", "fold", "trial", "endpoint", "scenario", "environment", "process", "label", "prediction"],
     ["model", "trial", "endpoint"], 147_165),
    ("handoff_predictions", os.path.join("20261105_mvp_handoff_samples_v1", "sample_predictions.csv"),
     ["trial", "scenario", "environment", "process", "endpoint", "label", "prediction", "fold_id", "model_tag"],
     ["trial", "endpoint", "model_tag"], 414),
    ("flow_events", os.path.join("20261105_mvp_handoff_samples_v1", "sample_flow_events.csv"),
     ["model_tag", "trial", "stream", "alarm_type", "start_endpoint", "end_endpoint", "start_t_sec", "end_t_sec",
      "prev_label", "next_label", "label", "duration_sec", "dwell_threshold_sec", "censored"],
     ["model_tag", "trial", "stream", "alarm_type", "start_endpoint", "end_endpoint"], 97),
]


def read(path, cols):
    df = pd.concat(pd.read_csv(os.path.join(RUNS, path), chunksize=20000), ignore_index=True)  # 메모리가 적어도 되게 나눠 읽는다
    missing = set(cols) - set(df.columns)
    assert not missing, f"{path}: 없는 컬럼 {missing}"
    df = df[cols].copy()
    if "censored" in df:  # True/False 글자 -> 1/0, 빈 칸은 NULL
        df["censored"] = df["censored"].map({True: 1, False: 0, "True": 1, "False": 0})
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    dry = ap.parse_args().dry_run
    con = cur = None
    if not dry:
        import pymysql
        con = pymysql.connect(host=os.getenv("MYSQL_HOST", "127.0.0.1"), port=int(os.getenv("MYSQL_PORT", "3306")),
                              user=os.getenv("MYSQL_USER", "root"), password=os.getenv("MYSQL_PWD", ""),
                              database=os.getenv("MYSQL_DB", "robot_ops"), charset="utf8mb4")
        cur = con.cursor()
    for table, path, cols, key, expect in JOBS:
        df = read(path, cols)
        dup = int(df.duplicated(subset=key).sum())
        print(f"{'[dry-run] ' if dry else ''}{table}: {len(df):,}행 (기대 {expect:,}) | 키 중복 {dup}")
        assert len(df) == expect and dup == 0, f"{table}: 기대값과 다름"
        if dry:
            continue
        data = list(df.astype(object).where(df.notna(), None).itertuples(index=False, name=None))
        cur.execute(f"TRUNCATE TABLE {table}")
        sql = f"INSERT INTO {table} ({','.join(cols)}) VALUES ({','.join(['%s'] * len(cols))})"
        for i in range(0, len(data), 5000):
            cur.executemany(sql, data[i:i + 5000])
        con.commit()
    if not dry:
        con.close()
        print("적재 완료")


if __name__ == "__main__":
    main()
