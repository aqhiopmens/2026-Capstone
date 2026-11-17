"""[탐색적, prereg §16] Stratosphere pcap 기반 TLS C&C 이진 모델(c2 대 benign) 평가.
분할·입력·사전 기준은 prereg §16 그대로이며 이 스크립트가 점수를 처음 계산한다.

Run: uv run python -m src.track_b.stratosphere_run --flows-run-id 2026-11-15_v3 --run-id 2026-11-15_v1
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.common.models import make_model
from src.common.results import sha256_file
from src.track_b.cesnet_pool import burst
from src.track_b.stratosphere_eval import FAMILY, assign, balanced_error, capture_id, has_server_payload, sample_cap, unseen_mask

SEEDS, K_MAIN, K_AUX, CAP_N, MIN_N = (0, 1, 2), 10, (5, 20), 3000, 100
FP_LIMIT, DET_LIMIT, UNSEEN_LIMIT = 0.01, 0.90, 0.80
SEQ = [f"seq_{i}" for i in range(30)]
BINS = (("2-5", 2, 5), ("6-9", 6, 9), ("10+", 10, 10**9))


def load(path):
    d = pd.read_csv(path, keep_default_na=False, low_memory=False)
    d = d[d.midstream == 0].copy()
    d["cap"] = d.pcap.map(capture_id)
    roles = d.cap.map(assign)
    d["role"], d["label"] = roles.str[0], roles.str[1]
    d = d[d.role != "excluded"].reset_index(drop=True)
    d["y"] = (d.label == "c2").astype(int)
    d["family"] = d.cap.map(FAMILY).fillna("")
    return d


def fit(seed, x, y):
    return make_model("rf", seed=seed, workers=2).fit(x, y)


def rate_rows(tag, k, seed, df, pred, subset_masks):
    rows = []
    for subset, mask in subset_masks.items():
        for cap, g in df[mask].groupby("cap"):
            rows.append(dict(tag=tag, k=k, seed=seed, subset=subset, cap=cap, role=g.role.iloc[0], label=g.label.iloc[0], family=g.family.iloc[0],
                             n=len(g), pos_rate=float(pred[g.index].mean())))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flows-run-id", required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    from src.common.config import DATA_DIR

    root = Path(__file__).resolve().parents[2]
    out = root / "outputs/results" / f"track_b_stratosphere_c2_{args.run_id}"
    if out.exists():
        raise FileExistsError("기존 결과를 덮어쓰지 않습니다")
    flows_path = DATA_DIR / "processed" / f"track_b_stratosphere_tls_{args.flows_run_id}" / "flows.csv"
    d = load(flows_path)
    rows, diag, d_rows, p1_rows = [], [], [], []

    for k in (K_MAIN,) + K_AUX:
        main_pop = has_server_payload(d[SEQ].to_numpy().astype(int), k)
        if k == K_MAIN:   # payload=1(서버 무응답) 비율 보고
            for cap, g in d.assign(no_server=~main_pop).groupby("cap"):
                p1_rows.append(dict(cap=cap, role=g.role.iloc[0], label=g.label.iloc[0], n=len(g), no_server_rate=float(g.no_server.mean())))
        pop = d[main_pop].reset_index(drop=True)
        seq = pop[SEQ].to_numpy().astype(int)
        x_with = burst(seq, k)                    # seq_0 포함(보고용)
        x = x_with.copy()
        x[:, 0] = 0                               # prereg §16 입력: ClientHello 길이 제외
        pc = pop[["payload_packets"]].to_numpy().astype(int)
        train_idx = sample_cap(pop[pop.role == "train"], CAP_N, seed=0).index.to_numpy()
        test_idx = pop.index[pop.role.isin(["test", "control"])].to_numpy()
        tr, te = pop.loc[train_idx], pop.loc[test_idx].reset_index(drop=True)
        ytr = tr.y.to_numpy()
        train_c2_ips = set(tr[tr.y == 1].server_ip)
        te["long"] = te.payload_packets >= k
        te["unseen"] = unseen_mask(x[test_idx], te.server_ip.to_numpy(), x[train_idx], train_c2_ips)
        te["unseen_vec"] = unseen_mask(x[test_idx], te.server_ip.to_numpy(), x[train_idx], set())
        masks = {"all": np.ones(len(te), bool), "long": te.long.to_numpy(), "unseen": (te.unseen | ((te.y == 0) & te.unseen_vec)).to_numpy()}
        masks = {s: pd.Series(m, index=te.index) for s, m in masks.items()}
        for seed in SEEDS:
            model = fit(seed, x[train_idx], ytr)
            pred = model.predict(x[test_idx])
            rows += rate_rows("main", k, seed, te, pred, masks)
            if k != K_MAIN:
                continue
            base = fit(seed, pc[train_idx], ytr).predict(pc[test_idx])
            tmask = (te.role == "test").to_numpy()
            for s in ("all", "unseen"):
                m = masks[s].to_numpy() & tmask
                d_rows.append(dict(seed=seed, subset=s, n=int(m.sum()), err_full=balanced_error(te.y[m], pred[m]), err_payload_only=balanced_error(te.y[m], base[m])))
            # 진단 모델들
            for tag, xs in (("with_seq0", x_with), ("seq0_only", x_with[:, :1]), ("payload_only", pc)):
                p = fit(seed, xs[train_idx], ytr).predict(xs[test_idx])
                rows += rate_rows(tag, k, seed, te, p, {"all": masks["all"]})
            # 구간별 수 맞춤 학습(진단)
            sel = []
            for _, lo, hi in BINS:
                b = tr[(tr.payload_packets >= lo) & (tr.payload_packets <= hi)]
                n = min((b.y == 1).sum(), (b.y == 0).sum())
                for yv in (0, 1):
                    sel += b[b.y == yv].sample(n=n, random_state=seed).index.tolist() if n else []
            if sel:
                pm = fit(seed, x[sel], pop.y[sel]).predict(x[test_idx])
                rows += rate_rows("matched_bins", k, seed, te, pm, {"all": masks["all"]})
            # 구간별 표(주 모델)
            for name, lo, hi in BINS:
                bm = pd.Series(((te.payload_packets >= lo) & (te.payload_packets <= hi)).to_numpy(), index=te.index)
                rows += rate_rows(f"bin_{name}", k, seed, te, pred, {"all": bm})
            # 같은 클래스 안 캡처 식별(환경 흔적)
            for yv in (0, 1):
                g = tr[tr.y == yv]
                xa_tr, xa_te, ya_tr, ya_te = train_test_split(x[g.index], g.cap.to_numpy(), test_size=0.3, random_state=seed, stratify=g.cap.to_numpy())
                acc = float((make_model("rf", seed=seed, workers=2).fit(xa_tr, ya_tr).predict(xa_te) == ya_te).mean())
                diag.append(dict(seed=seed, label="c2" if yv else "benign", capture_id_accuracy=acc, chance=float(g.cap.value_counts(normalize=True).max())))
        print("done k", k, flush=True)

    res = pd.DataFrame(rows)
    out.mkdir(parents=True)
    res.to_csv(out / "per_capture.csv", index=False)
    pd.DataFrame(p1_rows).to_csv(out / "no_server_payload_rate.csv", index=False)
    pd.DataFrame(d_rows).to_csv(out / "shortcut_baseline.csv", index=False)
    pd.DataFrame(diag).to_csv(out / "capture_id_accuracy.csv", index=False)

    # 사전 기준 §16 (k=10 주 모델, 모든 시드)
    m = res[(res.tag == "main") & (res.k == K_MAIN)]
    crit = {}

    def per_seed_ok(frame, check):
        return all(check(g) for _, g in frame.groupby("seed"))

    ben = m[(m.subset == "all") & (m.role == "test") & (m.label == "benign") & (m.n >= MIN_N)]
    crit["a_normal_fp"] = dict(passed=bool((ben.pos_rate <= FP_LIMIT).all()) if len(ben) else None, worst=float(ben.pos_rate.max()) if len(ben) else None, captures=sorted(ben.cap.unique()))
    for fam in ("TrickBot", "Dridex"):
        f = m[(m.subset == "all") & (m.role == "test") & (m.family == fam) & (m.n >= MIN_N)]
        ok = per_seed_ok(f, lambda g: g.pos_rate.mean() >= DET_LIMIT) if len(f) else None
        crit[f"b_detect_{fam}"] = dict(passed=ok, by_seed=[float(g.pos_rate.mean()) for _, g in f.groupby("seed")])
    u = m[(m.subset == "unseen") & (m.role == "test") & (m.label == "c2") & (m.n >= MIN_N)]
    crit["c_unseen"] = dict(passed=per_seed_ok(u, lambda g: g.pos_rate.mean() >= UNSEEN_LIMIT) if len(u) else None,
                            by_seed=[float(g.pos_rate.mean()) for _, g in u.groupby("seed")], captures=sorted(u.cap.unique()))
    dd = pd.DataFrame(d_rows)
    crit["d_vs_payload_only"] = dict(passed=bool((dd.err_full <= 0.5 * dd.err_payload_only).all()), rows=dd.to_dict("records"))
    lg = m[(m.subset == "long") & (m.role == "test") & (m.n >= MIN_N)]
    lg_ok = []
    if len(lg):
        lg_ok.append(bool(((lg.label == "benign") & (lg.pos_rate <= FP_LIMIT) | (lg.label == "c2") & (lg.pos_rate >= DET_LIMIT)).all()))
    crit["e_long"] = dict(passed=lg_ok[0] if lg_ok else None, captures=sorted(lg.cap.unique()))
    judged = [v["passed"] for v in crit.values() if v["passed"] is not None]
    crit["overall"] = dict(passed=bool(all(judged)) if judged else None, not_judged=[k_ for k_, v in crit.items() if k_ != "overall" and v["passed"] is None])
    (out / "criteria.json").write_text(json.dumps(crit, ensure_ascii=False, indent=2, default=float) + "\n", encoding="utf-8")
    (out / "metadata.json").write_text(json.dumps(dict(
        run_id=args.run_id, flows_sha256=sha256_file(flows_path), seeds=list(SEEDS), k_main=K_MAIN, k_aux=list(K_AUX), cap_n=CAP_N, min_n=MIN_N,
        limits=dict(fp=FP_LIMIT, detect=DET_LIMIT, unseen=UNSEEN_LIMIT),
        code_sha256={f"src/track_b/{n}.py": sha256_file(Path(__file__).with_name(f"{n}.py")) for n in ("stratosphere_run", "stratosphere_eval", "tls_flows")},
        note="탐색적, prereg §16. HIKARI 정상 오탐·Malicious_TLS 비교는 별도 스크립트로 보고"), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    print(json.dumps({k_: v["passed"] for k_, v in crit.items() if k_ != "overall"}, ensure_ascii=False), crit["overall"])
    print(m[(m.subset == "all") & (m.seed == 0)][["cap", "role", "label", "n", "pos_rate"]].round(4).to_string(index=False))
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
