"""10단계 작업 인식: 1D-CNN 학습 -> ONNX 내보내기. 같은 분할에서 RandomForest·HGB와 비교한다.

입력: export_windows.py 가 만든 .npz (X (N,20,27) 원본 값, y 0~9, train/val 분할은 SQL 의 window_split)
사용: python train_cnn.py --data data/windows_v0.npz --out artifacts/run1
설계 원칙
  - train/val 은 SQL 이 정한 분할(시나리오 단위, 겹침 0)을 그대로 쓴다. val 은 최종 평가에만 쓴다.
  - 조기 종료는 train 안에서 시나리오 단위로 떼어 낸 dev 로 한다 (val 로 모델을 고르지 않는다).
  - 정규화 값(평균·표준편차)은 train 창에서만 계산해서 ONNX 안에 넣는다. ONNX 입력은 센서 원본 값.
  - robot_slot, 공정(process) 은 입력에 쓰지 않는다 (EDA 에서 이득이 없었고, 운영 시 가용성이 불확실)."""
import argparse, json, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


class CNN(nn.Module):
    def __init__(self, f=27, c=10, w=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(f, w, 3, padding=1), nn.BatchNorm1d(w), nn.ReLU(),
            nn.Conv1d(w, 2 * w, 3, padding=1), nn.BatchNorm1d(2 * w), nn.ReLU(),
            nn.Conv1d(2 * w, 2 * w, 3, padding=1), nn.BatchNorm1d(2 * w), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(2 * w, c))

    def forward(self, x):  # x: (N, 20, 27) 정규화된 값
        return self.net(x.transpose(1, 2))


class Deployed(nn.Module):
    """정규화를 안에 넣은 배포용 모델. 입력은 센서 원본 값 (N, 20, 27)."""
    def __init__(self, cnn, mean, std):
        super().__init__()
        self.cnn = cnn
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))

    def forward(self, x):
        return self.cnn((x - self.mean) / self.std)


def summary(X):  # (N,20,27) -> (N,162): 평균·표준편차·최소·최대·마지막·변화량
    return np.concatenate([X.mean(1), X.std(1), X.min(1), X.max(1), X[:, -1], X[:, -1] - X[:, 0]], axis=1)


def predict(model, X, bs=1024):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(model(torch.from_numpy(X[i:i + bs])).numpy())
    return np.concatenate(out)


def macro(y, p):  # 정답에 나오는 단계만 평균 (sklearn 기본). 정답에 없는 단계는 제외
    return float(f1_score(y, p, average="macro", labels=np.unique(y), zero_division=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261106)
    ap.add_argument("--no-trees", action="store_true", help="RandomForest/HGB 비교를 건너뜀")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(2)
    rng = np.random.RandomState(a.seed)
    torch.manual_seed(a.seed)

    d = np.load(a.data)
    X, y, split, scn, env = d["X"], d["y"].astype(np.int64), d["split"], d["scenario"], d["env"]
    phases, feats = [str(p) for p in d["phases"]], [str(f) for f in d["features"]]
    tr, va = split == "train", split == "val"
    assert not (set(scn[tr]) & set(scn[va])), "train 과 val 에 같은 시나리오가 있음 (누수)"

    # train 안에서 시나리오 단위로 dev(조기 종료용) 15% 분리
    sc_tr = np.array(sorted(set(scn[tr])))
    dev_sc = set(rng.choice(sc_tr, size=max(1, int(0.15 * len(sc_tr))), replace=False))
    dev = tr & np.isin(scn, list(dev_sc))
    fit = tr & ~dev
    print(f"창: fit {fit.sum()} / dev {dev.sum()} / val {va.sum()} | 시나리오 dev {len(dev_sc)}개", flush=True)

    # 평균·표준편차: train 창에서만, 메모리를 아끼려고 나눠서 합산 (float64 로 누적)
    n_rows, s1, s2 = 0, np.zeros(X.shape[2]), np.zeros(X.shape[2])
    tr_idx = np.where(tr)[0]
    for i in range(0, len(tr_idx), 2000):
        c = X[tr_idx[i:i + 2000]].reshape(-1, X.shape[2]).astype(np.float64)
        n_rows += len(c); s1 += c.sum(0); s2 += (c * c).sum(0)
    mean = s1 / n_rows
    std = np.sqrt(np.maximum(s2 / n_rows - mean ** 2, 0)) + 1e-6
    Xn = X.astype(np.float32, copy=True)
    Xn -= mean.astype(np.float32)
    Xn /= std.astype(np.float32)

    cnt = np.bincount(y[fit], minlength=10).astype(np.float64)
    w = torch.tensor(cnt.sum() / (10 * np.maximum(cnt, 1)), dtype=torch.float32)
    model = CNN()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    lossf = nn.CrossEntropyLoss(weight=w)
    fit_idx = np.where(fit)[0]
    best, best_state, bad, log = -1.0, None, 0, []
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = rng.permutation(fit_idx)
        tot = 0.0
        for i in range(0, len(perm), 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            loss = lossf(model(torch.from_numpy(Xn[idx])), torch.from_numpy(y[idx]))
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        pd_ = predict(model, Xn[dev]).argmax(1)
        f1d, accd = macro(y[dev], pd_), accuracy_score(y[dev], pd_)
        sched.step(f1d)
        log.append((ep, tot / len(perm), accd, f1d))
        print(f"epoch {ep:2d} loss {tot / len(perm):.4f} dev acc {accd:.4f} macroF1 {f1d:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if f1d > best:
            best, bad = f1d, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                print("조기 종료", flush=True)
                break
    model.load_state_dict(best_state)
    pd.DataFrame(log, columns=["epoch", "loss", "dev_acc", "dev_macro_f1"]).to_csv(os.path.join(a.out, "train_log.csv"), index=False)

    # ---- 최종 평가 (val) ----
    res, preds = {}, {"window_id": d["window_id"][va], "y": y[va]}
    p_cnn = predict(model, Xn[va]).argmax(1)
    preds["cnn"] = p_cnn
    if not a.no_trees:
        Sf, Sv = summary(X[tr]), summary(X[va])
        rf = RandomForestClassifier(150, min_samples_leaf=2, class_weight="balanced", n_jobs=2, random_state=a.seed).fit(Sf, y[tr])
        preds["rf"] = rf.predict(Sv)
        hgb = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, l2_regularization=1.0, class_weight="balanced", random_state=a.seed).fit(Sf, y[tr])
        preds["hgb"] = hgb.predict(Sv)
    yv, ev = y[va], env[va]
    for name in [k for k in preds if k not in ("window_id", "y")]:
        p = preds[name]
        r = {"acc": accuracy_score(yv, p), "macro_f1": macro(yv, p), "macro_f1_fixed10": float(f1_score(yv, p, average="macro", labels=list(range(10)), zero_division=0))}
        for e, tag in (("S", "sim"), ("R", "real")):
            m = ev == e
            r[f"macro_f1_{tag}"], r[f"acc_{tag}"] = macro(yv[m], p[m]), accuracy_score(yv[m], p[m])
        res[name] = r
    print("\nval 결과 (train 으로 학습, val 은 처음 사용):")
    print(pd.DataFrame(res).T.round(4).to_string(), flush=True)
    rep = pd.DataFrame({"phase": phases, "val_windows": np.bincount(yv, minlength=10),
                        "f1_cnn": f1_score(yv, p_cnn, average=None, labels=list(range(10)), zero_division=0),
                        "recall_cnn": [float(((p_cnn == c) & (yv == c)).sum() / max((yv == c).sum(), 1)) for c in range(10)]}).round(3)
    print("\nCNN 단계별:\n" + rep.to_string(index=False), flush=True)
    rep.to_csv(os.path.join(a.out, "per_class_cnn.csv"), index=False)
    pd.DataFrame(preds).to_csv(os.path.join(a.out, "val_predictions.csv"), index=False)
    json.dump(res, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)

    # ---- ONNX (정규화 포함, 입력은 센서 원본 값) ----
    dep = Deployed(model, mean, std).eval()
    onnx_path = os.path.join(a.out, "cnn_phase10.onnx")
    kw = dict(opset_version=13, input_names=["window"], output_names=["logits"], dynamic_axes={"window": {0: "batch"}, "logits": {0: "batch"}})
    x0 = torch.from_numpy(X[:1])
    try:
        torch.onnx.export(dep, x0, onnx_path, dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(dep, x0, onnx_path, **kw)
    import onnx, onnxruntime as ort
    onnx.checker.check_model(onnx.load(onnx_path))
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    lo_onnx = np.concatenate([sess.run(None, {"window": X[va][i:i + 512]})[0] for i in range(0, va.sum(), 512)])
    lo_torch = predict(dep, X[va])
    par = {"max_abs_logit_diff": float(np.abs(lo_onnx - lo_torch).max()), "argmax_match": float((lo_onnx.argmax(1) == lo_torch.argmax(1)).mean()),
           "onnx_vs_pytorch_val_acc": [float(accuracy_score(yv, lo_onnx.argmax(1))), float(accuracy_score(yv, lo_torch.argmax(1)))]}
    print("\nONNX 일치 확인:", par, "| 파일", os.path.getsize(onnx_path), "bytes", flush=True)
    torch.save({"state": model.state_dict(), "mean": mean, "std": std}, os.path.join(a.out, "cnn.pt"))
    json.dump({"features": feats, "phases": phases, "mean": mean.tolist(), "std": std.tolist(), "parity": par, "seed": a.seed,
               "windows": {"fit": int(fit.sum()), "dev": int(dev.sum()), "val": int(va.sum())}}, open(os.path.join(a.out, "norm.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
