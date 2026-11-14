"""선택 자료(v2 시험 구간)에서 τ와 단계 구성을 고른다(prereg §1). 새 pcap 시험 점수는 쓰지 않는다.

순서: 5→10→20으로 공통 τ 선택 → 그 τ에서 20단계 유지 기준(keep_stage20, 세 시드 모두) → 유지 못 하면 5→10으로 τ를 다시 선택.
기준선 = 고정 k=10(같은 입력 부족 규칙, τ=0). 결과는 outputs/results/track_b_staged_<ID>/에 저장한다.
Run: uv run python -m src.track_b.staged_select --run-id <ID> --flows-run-id 2026-11-02_v1 --xml-flows-run-id 2026-10-31_v3 --probing-run-id 2026-11-08_v1
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.results import sha256_file
from src.track_b.staged import decide, keep_stage20, policy_metrics, select_tau

STAGE_K, SEEDS = (5, 10, 20), (0, 1, 2)
TAUS = np.arange(50, 101) / 100  # 누적 덧셈 금지: 0.50~1.00, 0.01 간격


def load(args):
    from src.common.config import DATA_DIR

    data_out = DATA_DIR / "predictions" / f"track_b_staged_{args.run_id}"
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
    return proba, rows, [p for p in paths]


def run_config(proba, rows, idx, baseline):
    stages = tuple(STAGE_K[i] for i in idx)
    ended, midstream, payload = rows.end_s.notna().to_numpy(), rows.midstream.to_numpy().astype(bool), rows.payload_packets.to_numpy()
    metrics = []
    for si, seed in enumerate(SEEDS):
        for tau in TAUS:
            d = decide(proba[si][:, list(idx), :], payload, ended, midstream, stages=stages, tau=float(tau))
            metrics.append(dict(seed=seed, tau=round(float(tau), 2), **policy_metrics(d, rows.label, rows.source)))
    metrics = pd.DataFrame(metrics)
    tau, table = select_tau(metrics, baseline)
    return metrics, tau, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--flows-run-id", required=True)
    parser.add_argument("--xml-flows-run-id", required=True)
    parser.add_argument("--probing-run-id", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    out = root / "outputs/results" / f"track_b_staged_{args.run_id}"
    if (out / "tau_selection.json").exists():
        raise FileExistsError("기존 τ 선택 결과를 덮어쓰지 않습니다")
    proba, rows, paths = load(args)
    ended, midstream, payload = rows.end_s.notna().to_numpy(), rows.midstream.to_numpy().astype(bool), rows.payload_packets.to_numpy()

    baseline = pd.DataFrame([dict(seed=seed, **policy_metrics(decide(proba[si][:, [1], :], payload, ended, midstream, stages=(10,), tau=0.0), rows.label, rows.source))
                             for si, seed in enumerate(SEEDS)])
    baseline.to_csv(out / "baseline_fixed_k10.csv", index=False)

    result = dict(run_id=args.run_id, taus=[float(TAUS[0]), float(TAUS[-1])])
    m3, tau3, table3 = run_config(proba, rows, (0, 1, 2), baseline)
    m3.to_csv(out / "metrics_5-10-20.csv", index=False)
    table3.to_csv(out / "tau_conditions_5-10-20.csv", index=False)
    result["tau_5-10-20"] = tau3
    keep = None
    if tau3 is not None:
        keep = []
        for si, seed in enumerate(SEEDS):
            d10 = decide(proba[si][:, [0, 1], :], payload, ended, midstream, stages=(5, 10), tau=tau3)
            d20 = decide(proba[si], payload, ended, midstream, stages=(5, 10, 20), tau=tau3)
            keep.append(dict(seed=seed, **keep_stage20(d10, d20, rows.label, payload, int(baseline.set_index("seed").loc[seed, "fp"]))))
        pd.DataFrame(keep).to_csv(out / "keep_stage20.csv", index=False)
    use20 = bool(keep) and all(k["keep"] for k in keep)
    result["keep_stage20_all_seeds"] = use20
    if use20:
        result["stages"], result["tau"] = [5, 10, 20], tau3
    else:
        m2, tau2, table2 = run_config(proba, rows, (0, 1), baseline)
        m2.to_csv(out / "metrics_5-10.csv", index=False)
        table2.to_csv(out / "tau_conditions_5-10.csv", index=False)
        result["tau_5-10"] = tau2
        result["stages"], result["tau"] = [5, 10], tau2
    result["selection_failed"] = result["tau"] is None
    from src.common.config import DATA_DIR

    result["inputs"] = {"proba": sha256_file(DATA_DIR / "predictions" / f"track_b_staged_{args.run_id}" / "proba.npy")}
    result["code_sha256"] = {f"src/track_b/{n}.py": sha256_file(Path(__file__).with_name(f"{n}.py")) for n in ("staged_select", "staged")}
    (out / "tau_selection.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.set_option("display.width", 220)
    print("baseline fixed k=10\n", baseline[["seed", "total", "benign_n", "fp", "decided", "hold_input", "attack_n", "detected"]].to_string(index=False))
    print("\n[5-10-20] τ 조건표(앞 10행)\n", table3.head(10).to_string(index=False))
    print("[5-10-20] 선택 τ:", tau3)
    if keep is not None:
        print("keep_stage20\n", pd.DataFrame(keep).to_string(index=False))
    print(json.dumps({k: result[k] for k in ("keep_stage20_all_seeds", "stages", "tau", "selection_failed")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
