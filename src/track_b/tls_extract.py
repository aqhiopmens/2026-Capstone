"""[탐색적, prereg §16 예정] Stratosphere pcap에서 ClientHello 기반 TLS 연결을 뽑아 flows.csv로 저장한다(라벨 없음).
라벨은 클라이언트 IP를 확인한 뒤 별도 단계에서 붙인다.

Run: uv run python -m src.track_b.tls_extract --run-id <ID>
"""

import argparse
import csv
import json
from pathlib import Path

from src.common.results import sha256_file
from src.track_b.tls_flows import assemble_tls_flows, flows_to_rows, iter_packets_with_prefix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    from src.common.config import DATA_DIR

    root = DATA_DIR / "raw" / "stratosphere"
    out = DATA_DIR / "processed" / f"track_b_stratosphere_tls_{args.run_id}"
    if out.exists():
        raise FileExistsError("기존 결과를 덮어쓰지 않습니다")
    pcaps = sorted(p for p in root.rglob("*.pcap") if not (p.name.endswith(".pcap") and (p.with_suffix(".classic.pcap")).exists()))
    rows, meta = [], []
    for path in pcaps:
        flows = assemble_tls_flows(iter_packets_with_prefix(path, prefix_len=1460))
        rows += flows_to_rows(flows, f"{path.parent.name}/{path.name}")
        meta.append(dict(pcap=f"{path.parent.name}/{path.name}", bytes=path.stat().st_size, tls_flows=len(flows), sha256=sha256_file(path)))
        print(meta[-1]["pcap"], len(flows), flush=True)
    out.mkdir(parents=True)
    with open(out / "flows.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "metadata.json").write_text(json.dumps(dict(run_id=args.run_id, captures=meta, note="라벨 없음, 탐색적 prereg §16 예정"), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
