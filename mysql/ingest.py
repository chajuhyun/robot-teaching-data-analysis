"""원본 zip(RB CSV, 3D JSON)을 MySQL에 적재한다. zip은 풀지 않고 직접 읽는다.

사용:  python ingest.py --dry-run   (DB 없이 읽기·컬럼·행 수만 점검)
       python ingest.py             (적재. 기존 데이터는 비우고 다시 넣는다)
접속 정보는 환경변수로: MYSQL_HOST(127.0.0.1) MYSQL_PORT(3306) MYSQL_USER(root) MYSQL_PWD MYSQL_DB(robot_ops)
비밀번호는 이 파일에 쓰지 않는다.
"""
import argparse, glob, json, os, re, zipfile
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "14.제조 공정 자동화 구현 로봇 티칭 데이터", "3.개방데이터", "1.데이터")
SPLIT = {"Training": "train", "Validation": "val"}
EXPECT_ROWS, EXPECT_FILES = 372_562, 324

SIGNALS = ("angle", "velocity", "torque", "acceleration")
COLS = (["session_id", "t", "ts", "current_task", "ee_x", "ee_y", "ee_z", "ee_rx", "ee_ry", "ee_rz"]
        + [f"joint{i}_{s}" for s in SIGNALS for i in range(1, 8)]
        + ["waypoint", "description", "current_group"])
TEXT = ["current_task", "waypoint", "description", "current_group"]


def zips(pattern):
    for p in sorted(glob.glob(os.path.join(DATA, pattern))):
        yield p, SPLIT[next(k for k in SPLIT if os.sep + k + os.sep in p)]


def load_scenarios():
    out = {}
    for p, _ in zips("*/02.라벨링데이터/*(3D)_JSON.zip"):
        with zipfile.ZipFile(p) as z:
            for n in z.namelist():
                m = re.search(r"M_3D_([SR])_([A-Z]+)_(\d+)\.json$", n)
                if m:
                    j = json.loads(z.read(n).decode("utf-8-sig"))
                    robots = [r["Robot"].replace("Hyundia_", "Hyundai_") for r in j["Robot_info"]]  # 원본 오타
                    out[f"{m[1]}_{m[2]}_{m[3]}"] = (m[1], m[2], j["Process"], robots)
    return out


def load_sessions():
    """(session_id, scenario_id, trial, split, DataFrame[COLS]) 를 하나씩 내보낸다."""
    for p, split in zips("*/01.원천데이터/*(RB).zip"):
        with zipfile.ZipFile(p) as z:
            for n in sorted(z.namelist()):
                m = re.search(r"M_RB_([SR])_([A-Z]+)_(\d+)_(\d+)\.csv$", n)
                if not m:
                    continue
                df = pd.read_csv(z.open(n), encoding="utf-8-sig", dtype={c: str for c in TEXT})
                df.columns = df.columns.str.lower()
                df["session_id"] = os.path.basename(n)[:-4]
                df["t"] = range(len(df))
                df["ts"] = pd.to_datetime(df.pop("timestamp"))
                for c in COLS:  # 파일마다 있는 컬럼이 다르다(joint7, waypoint, description, current_group)
                    if c not in df:
                        df[c] = pd.NA
                num = [c for c in COLS if c not in TEXT + ["session_id", "ts"]]
                df[num] = df[num].apply(pd.to_numeric, errors="raise")
                yield df["session_id"].iat[0], f"{m[1]}_{m[2]}_{m[3]}", int(m[4]), split, df[COLS]


def to_rows(df):
    d = df.copy()
    d["ts"] = d["ts"].dt.strftime("%Y-%m-%d %H:%M:%S.%f").str[:-3]
    return list(d.astype(object).where(d.notna(), None).itertuples(index=False, name=None))


def schema_columns():
    sql = open(os.path.join(HERE, "01_schema.sql"), encoding="utf-8").read()
    body = sql.split("CREATE TABLE samples (")[1].split("PRIMARY KEY")[0]
    return set(re.findall(r"\b([a-z_0-9]+)\s+(?:VARCHAR|INT|DATETIME|DOUBLE)", body))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    dry = ap.parse_args().dry_run

    scn = load_scenarios()
    assert set(schema_columns()) == set(COLS), f"스키마와 COLS 불일치: {set(schema_columns()) ^ set(COLS)}"
    con = cur = None
    if not dry:
        import pymysql  # pip install pymysql
        con = pymysql.connect(host=os.getenv("MYSQL_HOST", "127.0.0.1"), port=int(os.getenv("MYSQL_PORT", "3306")),
                              user=os.getenv("MYSQL_USER", "root"), password=os.getenv("MYSQL_PWD", ""),
                              database=os.getenv("MYSQL_DB", "robot_ops"), charset="utf8mb4")
        cur = con.cursor()
        cur.execute("SET FOREIGN_KEY_CHECKS = 0")
        for t in ("samples", "sessions", "scenario_robots", "scenarios"):
            cur.execute(f"TRUNCATE TABLE {t}")
        cur.execute("SET FOREIGN_KEY_CHECKS = 1")
        for sid, (env, grp, proc, robots) in scn.items():
            cur.execute("INSERT INTO scenarios VALUES (%s,%s,%s,%s)", (sid, env, grp, proc))
            cur.executemany("INSERT INTO scenario_robots VALUES (%s,%s,%s)", [(sid, i + 1, r) for i, r in enumerate(robots)])
        con.commit()

    ins = f"INSERT INTO samples ({','.join(COLS)}) VALUES ({','.join(['%s'] * len(COLS))})"
    files = rows = 0
    split_cnt, missing = {}, []
    for session_id, scenario_id, trial, split, df in load_sessions():
        files += 1; rows += len(df); split_cnt[split] = split_cnt.get(split, 0) + 1
        if scenario_id not in scn:
            missing.append(scenario_id)
        if not dry:
            cur.execute("INSERT INTO sessions VALUES (%s,%s,%s,%s,%s)", (session_id, scenario_id, trial, split, len(df)))
            data = to_rows(df)
            for i in range(0, len(data), 5000):
                cur.executemany(ins, data[i:i + 5000])
            con.commit()
    print(f"{'[dry-run] ' if dry else ''}파일 {files} (기대 {EXPECT_FILES}) | 행 {rows:,} (기대 {EXPECT_ROWS:,}) | 분할 {split_cnt}")
    print(f"시나리오 JSON {len(scn)}개 | 시나리오 정보가 없는 세션: {sorted(set(missing)) or '없음'}")
    assert files == EXPECT_FILES and rows == EXPECT_ROWS and not missing, "기대값과 다름"
    if not dry:
        con.close()
        print("적재 완료. 검증은 06_checks.sql 로 직접 해 보세요.")


if __name__ == "__main__":
    main()
