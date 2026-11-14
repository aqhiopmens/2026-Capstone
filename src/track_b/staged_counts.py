"""τ 선택 전 건수표(prereg §1): τ 격자 전체에서 시드×실제 클래스×단계×상태별 연결 수. 정답 라벨과 예측 라벨의 일치(재현율)는 쓰지 않는다.

확인용: 거의 모두 k=5에서 끝나는지(추가 관측이 작동하는지), 입력 부족 보류가 얼마인지.
Run: uv run python -m src.track_b.staged_counts --run-id <staged_run의 run-id> --flows-run-id 2026-11-02_v1 --xml-flows-run-id 2026-10-31_v3 --probing-run-id 2026-11-08_v1
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.track_b.staged import decide

CONFIGS = {"5-10-20": (0, 1, 2), "5-10": (0, 1)}  # 확률 단계 인덱스(proba의 3번째 축: 5·10·20)
STAGE_K = (5, 10, 20)
SEEDS = (0, 1, 2)
TAUS = np.arange(50, 101) / 100


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--flows-run-id", required=True)
    parser.add_argument("--xml-flows-run-id", required=True)
    parser.add_argument("--probing-run-id", required=True)
    args = parser.parse_args()
    from src.common.config import DATA_DIR

    root = Path(__file__).resolve().parents[2]
    out = root / "outputs/results" / f"track_b_staged_{args.run_id}" / "counts_by_stage.csv"
    if out.exists():
        raise FileExistsError("기존 건수표를 덮어쓰지 않습니다")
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
    assert (rows.pcap.to_numpy() == test.pcap.to_numpy()).all() and (rows.flow_id.to_numpy() == test.flow_id.to_numpy()).all()  # 행 순서가 proba와 같다
    ended, midstream = rows.end_s.notna().to_numpy(), rows.midstream.to_numpy().astype(bool)
    payload = rows.payload_packets.to_numpy()
    actual, source = rows.label.to_numpy(), rows.source.to_numpy()

    parts = []
    for name, idx in CONFIGS.items():
        stages = tuple(STAGE_K[i] for i in idx)
        for si, seed in enumerate(SEEDS):
            for tau in TAUS:
                d = decide(proba[si][:, list(idx), :], payload, ended, midstream, stages=stages, tau=float(tau))
                g = pd.DataFrame(dict(actual=actual, source=source, stage_k=d.stage_k, status=d.status, padded=d.padded)).groupby(
                    ["actual", "source", "stage_k", "status", "padded"]).size().rename("rows").reset_index()
                parts.append(g.assign(config=name, seed=seed, tau=round(float(tau), 2)))
    table = pd.concat(parts, ignore_index=True)[["config", "seed", "tau", "actual", "source", "stage_k", "status", "padded", "rows"]]
    table.to_csv(out, index=False)

    pd.set_option("display.width", 220)
    for tau in (0.50, 0.80, 0.95, 1.00):  # 요약: 시드 0, 5-10-20, 실제 클래스별로 어느 단계에서 끝났는지
        t = table[(table.config == "5-10-20") & (table.seed == 0) & (table.tau == tau)]
        t = t.assign(end=np.where(t.status == "decided", "decided@" + t.stage_k.astype(str), t.status))
        print(f"\n[τ={tau:.2f}] 5-10-20, seed 0")
        print(t.pivot_table(index="actual", columns="end", values="rows", aggfunc="sum", fill_value=0).to_string())
    print("\nDONE", out)


if __name__ == "__main__":
    main()
