"""SQL(04_windows, 05_split 결과)에서 학습용 창 파일(.npz)을 내보낸다.

사용:  python export_windows.py --out ../model_v2/data/windows.npz                 (MySQL, 환경변수는 ingest.py 와 같음)
       python export_windows.py --db sqlite:경로/replica.db --out windows_v0.npz    (검증용 SQLite 복제본)
내보내는 것: X (N, 20, 27) float32 원본 값(정규화 전), y (N,) 0~9, 창 ID, 세션, 시나리오, 환경, train/val, robot_slot.
정규화는 학습 스크립트가 train 창에서만 계산한다 (val 정보가 새지 않게)."""
import argparse, os, sqlite3
import numpy as np

PHASES = ["wait", "home", "mobile", "vision", "pick_on", "place_on", "pick_retreat", "place_retreat", "approach", "transit"]
SIGNALS = ("angle", "velocity", "torque", "acceleration")
FEATURES = [f"joint{i}_{s}" for s in SIGNALS for i in range(1, 7)] + ["ee_x", "ee_y", "ee_z"]   # 27개, 순서 고정
T = 20

SQL_ROWS = f"""
SELECT w.window_id, {', '.join('p.' + c for c in FEATURES)}
FROM windows w
JOIN samples p ON p.session_id = w.session_id AND p.t BETWEEN w.t_start AND w.t_end
ORDER BY w.window_id, p.t"""

SQL_META = """
SELECT w.window_id, w.session_id, c.scenario_id, ws.env, ws.data_split, w.phase, w.robot_slot
FROM windows w
JOIN window_split ws ON ws.window_id = w.window_id
JOIN sessions s ON s.session_id = w.session_id
JOIN scenarios c ON c.scenario_id = s.scenario_id
ORDER BY w.window_id"""


def connect(spec):
    if spec.startswith("sqlite:"):
        return sqlite3.connect(spec[len("sqlite:"):])
    import pymysql
    return pymysql.connect(host=os.getenv("MYSQL_HOST", "127.0.0.1"), port=int(os.getenv("MYSQL_PORT", "3306")),
                           user=os.getenv("MYSQL_USER", "root"), password=os.getenv("MYSQL_PWD", ""),
                           database=os.getenv("MYSQL_DB", "robot_ops"), charset="utf8mb4")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="mysql")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    con = connect(a.db)
    cur = con.cursor()
    cur.execute(SQL_META)
    meta = cur.fetchall()
    n = len(meta)
    wid = np.array([m[0] for m in meta], dtype=np.int32)
    X = np.empty((n * T, len(FEATURES)), dtype=np.float32)
    ids = np.empty(n * T, dtype=np.int32)
    cur.execute(SQL_ROWS)
    i = 0
    while True:
        chunk = cur.fetchmany(100_000)
        if not chunk:
            break
        arr = np.asarray(chunk, dtype=np.float64)
        ids[i:i + len(arr)] = arr[:, 0]
        X[i:i + len(arr)] = arr[:, 1:]
        i += len(arr)
    assert i == n * T, f"창 안의 행 수가 맞지 않음: {i} != {n}*{T}"
    assert (ids.reshape(n, T) == wid[:, None]).all(), "창 ID 와 행 순서가 어긋남"
    assert not np.isnan(X).any(), "특징에 결측이 있음"
    X = X.reshape(n, T, len(FEATURES))
    y = np.array([PHASES.index(m[5]) for m in meta], dtype=np.int8)
    np.savez_compressed(
        a.out, X=X, y=y, window_id=wid,
        session=np.array([m[1] for m in meta]), scenario=np.array([m[2] for m in meta]),
        env=np.array([m[3] for m in meta]), split=np.array([m[4] for m in meta]),
        robot_slot=np.array([m[6] for m in meta], dtype=np.int8),
        features=np.array(FEATURES), phases=np.array(PHASES))
    sp = np.array([m[4] for m in meta])
    print(f"저장: {a.out} | X {X.shape} | train {int((sp == 'train').sum())} / val {int((sp == 'val').sum())} | 클래스별 {np.bincount(y, minlength=10).tolist()}")


if __name__ == "__main__":
    main()
