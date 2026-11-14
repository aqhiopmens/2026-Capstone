"""연속 판정의 선택 자료 실행(prereg §1): 기준선, 건수표(점수 아님), τ 선택, 대체 규칙(k=4..20). 새 pcap 시험 점수는 쓰지 않는다.

Run: uv run python -m src.track_b.continuous_select --run-id <staged_run의 run-id> --flows-run-id 2026-11-02_v1 --xml-flows-run-id 2026-10-31_v3 --probing-run-id 2026-11-08_v1
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.results import sha256_file
from src.track_b.staged import ATTACK_LABELS, LABELS, _ATTACK_IDX, decide, decide_continuous, policy_metrics, select_tau

SEEDS = (0, 1, 2)
TAUS = np.arange(50, 101) / 100  # 누적 덧셈 금지
PREFIX = "track_b_continuous_"
K10 = 9  # proba 시점 축에서 k=10의 위치


def load(args):
    from src.common.config import DATA_DIR

    data_out = DATA_DIR / "predictions" / f"{PREFIX}{args.run_id}"
    proba = np.load(data_out / "proba.npy")
    test = pd.read_csv(data_out / "test_rows.csv", keep_default_na=False)
    end = pd.read_csv(data_out / "end_evidence.csv")
    paths = [DATA_DIR / "processed" / f"track_b_https_{args.flows_run_id}" / "flows.csv",
             DATA_DIR / "processed" / f"track_b_{args.xml_flows_run_id}" / "flows.csv",
             DATA_DIR / "processed" / f"track_b_https_probing_{args.probing_run_id}" / "flows.csv"]
    mid = pd.concat([pd.read_csv(p, usecols=["pcap", "flow_id", "midstream"], keep_default_na=False) for p in paths])
    rows = test.merge(end, on=["pcap", "flow_id"], how="left", validate="one_to_one").merge(mid, on=["pcap", "flow_id"], how="left", validate="one_to_one")
    assert len(rows) == len(test) == proba.shape[1] and rows.midstream.notna().all()
    assert (rows.pcap.to_numpy() == test.pcap.to_numpy()).all() and (rows.flow_id.to_numpy() == test.flow_id.to_numpy()).all()
    return proba, rows, data_out


def run_policy(proba, rows, k_start):
    ended, midstream, payload = rows.end_s.notna().to_numpy(), rows.midstream.to_numpy().astype(bool), rows.payload_packets.to_numpy()
    out = []
    for si, seed in enumerate(SEEDS):
        for tau in TAUS:
            d = decide_continuous(proba[si], payload, ended, midstream, tau=float(tau), k_start=k_start)
            out.append((seed, round(float(tau), 2), d))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--flows-run-id", required=True)
    parser.add_argument("--xml-flows-run-id", required=True)
    parser.add_argument("--probing-run-id", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    out = root / "outputs/results" / f"{PREFIX}{args.run_id}"
    if (out / "tau_selection.json").exists():
        raise FileExistsError("기존 τ 선택 결과를 덮어쓰지 않습니다")
    proba, rows, data_out = load(args)
    ended, midstream, payload = rows.end_s.notna().to_numpy(), rows.midstream.to_numpy().astype(bool), rows.payload_packets.to_numpy()
    actual, source = rows.label.to_numpy(), rows.source.to_numpy()

    baseline = pd.DataFrame([dict(seed=seed, **policy_metrics(decide(proba[si][:, [K10], :], payload, ended, midstream, stages=(10,), tau=0.0), actual, source))
                             for si, seed in enumerate(SEEDS)])
    baseline.to_csv(out / "baseline_fixed_k10.csv", index=False)

    # 건수표(점수 아님): τ·시드·실제 클래스·출처·상태·첫 경보 k(또는 마지막 확인)·패딩 여부별 연결 수
    runs = run_policy(proba, rows, k_start=1)
    parts = []
    for seed, tau, d in runs:
        g = pd.DataFrame(dict(actual=actual, source=source, status=d.status, stage_k=d.stage_k, padded=d.padded)).groupby(
            ["actual", "source", "status", "stage_k", "padded"]).size().rename("rows").reset_index()
        parts.append(g.assign(seed=seed, tau=tau))
    pd.concat(parts, ignore_index=True)[["seed", "tau", "actual", "source", "status", "stage_k", "padded", "rows"]].to_csv(out / "counts_by_k.csv", index=False)

    # 정상 연결의 k별 최대 공격 확률 분포(입력이 실제로 있는 시점만)
    benign = actual == "benign"
    dist = []
    for si, seed in enumerate(SEEDS):
        amax = proba[si][:, :, _ATTACK_IDX].max(axis=2)
        for k in range(1, proba.shape[2] + 1):
            m = benign & (payload >= k) & ~midstream
            v = amax[m, k - 1]
            dist.append(dict(seed=seed, k=k, rows=int(m.sum()), p50=float(np.quantile(v, .5)), p99=float(np.quantile(v, .99)),
                             p999=float(np.quantile(v, .999)), max=float(v.max()), ge_0_5=int((v >= 0.5).sum()), ge_0_9=int((v >= 0.9).sum())))
    pd.DataFrame(dist).to_csv(out / "normal_max_attack_by_k.csv", index=False)

    def select(k_start, tag):
        metrics = pd.DataFrame([dict(seed=seed, tau=tau, **policy_metrics(d, actual, source)) for seed, tau, d in run_policy(proba, rows, k_start)])
        metrics.to_csv(out / f"metrics_{tag}.csv", index=False)
        tau, table = select_tau(metrics, baseline)
        table.to_csv(out / f"tau_conditions_{tag}.csv", index=False)
        return tau, table

    tau, table = select(1, "k1-20")
    result = dict(run_id=args.run_id, k_start=1, tau=tau)
    if tau is None:  # 사전 지정 대체(선택 자료에서만, 한 번): k=4..20
        tau, table = select(4, "k4-20")
        result.update(fallback_k4=True, k_start=4, tau=tau)
    result["selection_failed"] = result["tau"] is None
    from src.common.config import DATA_DIR

    result["proba_sha256"] = sha256_file(data_out / "proba.npy")
    result["code_sha256"] = {f"src/track_b/{n}.py": sha256_file(Path(__file__).with_name(f"{n}.py")) for n in ("continuous_select", "staged")}
    (out / "tau_selection.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.set_option("display.width", 220)
    print("baseline fixed k=10\n", baseline[["seed", "total", "benign_n", "fp", "decided", "hold_input", "attack_n", "detected"]].to_string(index=False))
    print("\nτ 조건표(앞 12행)\n", table.head(12).to_string(index=False))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
