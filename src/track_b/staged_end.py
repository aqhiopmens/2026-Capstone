"""시험 자료 pcap을 다시 읽어 연결별 종료 근거 시각(end_s)을 만들고 무결성을 점검한다(staged.end_evidence).

근거 = RST 또는 양방향 FIN 관측. flows.csv의 closed(FIN/RST 하나만 봐도 참)로는 알 수 없어 패킷을 다시 읽는다.
Run: uv run python -m src.track_b.staged_end --run-id <staged_run의 run-id> --flows-run-id 2026-11-02_v1 --xml-flows-run-id 2026-10-31_v3 --probing-run-id 2026-11-08_v1
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.results import sha256_file
from src.track_b.staged import end_evidence, pcap_packets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--flows-run-id", required=True)
    parser.add_argument("--xml-flows-run-id", required=True)
    parser.add_argument("--probing-run-id", required=True)
    args = parser.parse_args()
    from src.common.config import DATA_DIR

    root = Path(__file__).resolve().parents[2]
    out = root / "outputs/results" / f"track_b_staged_{args.run_id}"
    data_out = DATA_DIR / "predictions" / f"track_b_staged_{args.run_id}"
    if (data_out / "end_evidence.csv").exists() or (out / "end_integrity.csv").exists():
        raise FileExistsError("기존 종료 근거 결과를 덮어쓰지 않습니다")
    test = pd.read_csv(data_out / "test_rows.csv", keep_default_na=False)
    paths = [DATA_DIR / "processed" / f"track_b_https_{args.flows_run_id}" / "flows.csv",
             DATA_DIR / "processed" / f"track_b_{args.xml_flows_run_id}" / "flows.csv",
             DATA_DIR / "processed" / f"track_b_https_probing_{args.probing_run_id}" / "flows.csv"]
    cols = ["pcap", "flow_id", "client_ip", "client_port", "server_ip", "start_ts", "duration", "payload_packets", "midstream", "closed"] + [f"t_{i}" for i in range(30)]
    flows = pd.concat([pd.read_csv(p, usecols=cols, keep_default_na=False) for p in paths], ignore_index=True)
    for c in [f"t_{i}" for i in range(30)]:
        flows[c] = pd.to_numeric(flows[c], errors="coerce")  # 빈 칸("")을 NaN으로

    parts = []
    for pcap in sorted(test.pcap.unique()):
        f = flows[flows.pcap == pcap].reset_index(drop=True)
        print("read", pcap, "flows", len(f), flush=True)
        raw = DATA_DIR / "raw" / "hikari" / pcap
        f = f.assign(end_s=end_evidence(pcap_packets(raw), f))
        parts.append(f)
        print("done", pcap, "evidence", int(f.end_s.notna().sum()), flush=True)
    res = pd.concat(parts, ignore_index=True)
    data_out.mkdir(parents=True, exist_ok=True)
    res[["pcap", "flow_id", "end_s"]].to_csv(data_out / "end_evidence.csv", index=False)

    last_t = res[[f"t_{i}" for i in range(30)]].max(axis=1)  # 저장된 마지막 payload 시각(최대 30개)
    ev = res.end_s.notna()
    integrity = pd.DataFrame([dict(
        pcap=p, flows=len(g), with_evidence=int(g.end_s.notna().sum()), closed=int(g.closed.sum()),
        evidence_but_not_closed=int((g.end_s.notna() & (g.closed == 0)).sum()),   # 0이어야 정상(아니면 버그)
        closed_but_no_evidence=int(((g.closed == 1) & g.end_s.isna()).sum()),
        end_after_duration=int((g.end_s > g.duration + 1e-6).sum()),
        end_before_last_payload=int((g.end_s < last_t[g.index] - 1e-6).sum()))
        for p, g in res.groupby("pcap")])
    integrity.to_csv(out / "end_integrity.csv", index=False)
    (out / "end_metadata.json").write_text(json.dumps(dict(
        run_id=args.run_id, flows_sha256={str(p.relative_to(DATA_DIR)): sha256_file(p) for p in paths},
        end_evidence_sha256=sha256_file(data_out / "end_evidence.csv"),
        code_sha256={f"src/track_b/{n}.py": sha256_file(Path(__file__).with_name(f"{n}.py")) for n in ("staged_end", "staged")},
        note="종료 근거=RST 또는 양방향 FIN. 원본 pcap은 크기가 커서 SHA를 계산하지 않음(파일 크기 기록)",
        pcap_sizes={p: (DATA_DIR / "raw" / "hikari" / p).stat().st_size for p in sorted(test.pcap.unique())}),
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.set_option("display.width", 200)
    print(integrity.to_string(index=False))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
