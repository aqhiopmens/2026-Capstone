"""새 HIKARI pcap 4개(prereg §데이터 분리)의 443 연결을 추출하고 라벨·종료 근거를 만든다. 모델 점수는 계산하지 않는다.

라벨 규칙(기존 규칙과 같음): 공격자 클라이언트 IP → 피해자 서버:443 = 파일명의 공격 유형, 그 밖의 443 = 정상.
- 2022 XML 04-11·04-12, HTTPS 04-12: 공격자 203.178.143.112 → 피해자 184.0.48.150·184.0.48.169 (https_flows_2022와 같음)
- 2021 SCANCMS 05-02_1659: 공격자 103.255.15.150 → 피해자 128.199.242.104, probing (같은 날 05-02_1206의 https_probing 규칙과 같다고 가정, 보고서에 가정으로 적는다)
Run: uv run python -m src.track_b.continuous_new_flows --run-id <ID>
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.results import sha256_file
from src.track_b.pcap_flows import assemble_flows, flow_rows
from src.track_b.staged import end_evidence, pcap_packets

NEW = {
    "Monday_2022-04-11_0622_BRUTEFORCE_XML_150s.pcap": dict(dir="hikari", day="2022-04-11", attacker="203.178.143.112",
                                                             victims=("184.0.48.150", "184.0.48.169"), attack="bruteforce_xml"),
    "Tuesday_2022-04-12_1418_BRUTEFORCE_XML_169s.pcap": dict(dir="hikari_converted", day="2022-04-12", attacker="203.178.143.112",
                                                              victims=("184.0.48.150", "184.0.48.169"), attack="bruteforce_xml"),
    "Tuesday_2022-04-12_0554_BRUTEFORCE_HTTPS_169s.pcap": dict(dir="hikari_converted", day="2022-04-12", attacker="203.178.143.112",
                                                                victims=("184.0.48.150", "184.0.48.169"), attack="bruteforce_https"),
    "Sunday_2021-05-02_1659.pcap": dict(dir="hikari", day="2021-05-02", attacker="103.255.15.150",
                                         victims=("128.199.242.104",), attack="probing"),
    # prereg §18 독립 확인용(다른 2022 캡처와 같은 공격자·피해자라는 잠정 규칙, 제공 라벨과 따로 대조)
    "Sunday_2022-04-10_2335_BRUTEFORCE_HTTPS_150s.pcap": dict(dir="hikari", day="2022-04-10", attacker="203.178.143.112",
                                                               victims=("184.0.48.150", "184.0.48.169"), attack="bruteforce_https", only=True),
}
KEY = ["client_ip", "client_port", "server_ip", "start_ts"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--known-flows", nargs="*", default=[], help="학습·선택에 쓴 flows.csv(processed 아래 상대 경로). 새 pcap 연결과 키 중복을 점검")
    parser.add_argument("--only", default="", help="이 pcap 이름 하나만 추출(§18 Sunday 독립 확인용)")
    args = parser.parse_args()
    captures = {k: v for k, v in NEW.items() if (k == args.only if args.only else not v.get("only"))}
    if not captures:
        raise ValueError(f"알 수 없는 pcap: {args.only}")
    from src.common.config import DATA_DIR

    root = Path(__file__).resolve().parents[2]
    out_dir = DATA_DIR / "processed" / f"track_b_continuous_new_{args.run_id}"
    res_dir = root / "outputs/results" / f"track_b_continuous_new_{args.run_id}"
    if out_dir.exists() or res_dir.exists():
        raise FileExistsError("기존 결과를 덮어쓰지 않습니다")
    parts, status = [], []
    for name, cap in captures.items():
        path = DATA_DIR / "raw" / cap["dir"] / name
        flows, skipped, tcp = assemble_flows(str(path))
        rows = pd.DataFrame(flow_rows(flows, name, dict(day=cap["day"], attacker="", victim="", attack="")))
        is_attack = (rows.client_ip == cap["attacker"]) & rows.server_ip.isin(cap["victims"])
        rows["label"] = np.where(is_attack, cap["attack"], "benign")
        rows["end_s"] = end_evidence(pcap_packets(path), rows)
        parts.append(rows)
        status.append(dict(pcap=name, flows=len(rows), tcp_packets=tcp, skipped=dict(skipped), attack=int(is_attack.sum()), size=path.stat().st_size,
                           with_end_evidence=int(rows.end_s.notna().sum()), closed=int(rows.closed.sum()),
                           evidence_but_not_closed=int((rows.end_s.notna() & (rows.closed == 0)).sum()),
                           end_after_duration=int((rows.end_s > rows.duration + 1e-6).sum())))
        print("done", name, status[-1], flush=True)
    flows = pd.concat(parts, ignore_index=True)
    out_dir.mkdir(parents=True)
    res_dir.mkdir(parents=True)
    flows.to_csv(out_dir / "flows.csv", index=False)

    known = [pd.read_csv(DATA_DIR / "processed" / p, usecols=KEY, keep_default_na=False) for p in args.known_flows]
    overlap = 0
    if known:
        k = pd.concat(known)
        overlap = int(flows[KEY].astype({"client_port": "int64"}).merge(k.astype({"client_port": "int64"}), on=KEY).shape[0])
    summary = flows.groupby(["pcap", "label"]).agg(rows=("label", "size"), payload0=("payload_packets", lambda s: int((s == 0).sum())),
                                                   midstream=("midstream", "sum"), ge10=("payload_packets", lambda s: int((s >= 10).sum())),
                                                   ge20=("payload_packets", lambda s: int((s >= 20).sum()))).reset_index()
    summary.to_csv(res_dir / "new_flow_summary.csv", index=False)
    (res_dir / "metadata.json").write_text(json.dumps(dict(
        run_id=args.run_id, captures={k: {**v, "victims": list(v["victims"])} for k, v in captures.items()}, status=status, key_overlap_with_known=overlap,
        known_flows=args.known_flows, flows_sha256=sha256_file(out_dir / "flows.csv"),
        code_sha256={f"src/track_b/{n}.py": sha256_file(Path(__file__).with_name(f"{n}.py")) for n in ("continuous_new_flows", "staged", "pcap_flows")},
        note="점수 계산 없음. 라벨은 공격자 IP→피해자 규칙. 2021 SCANCMS 1659는 1206과 같은 공격자·피해자라는 가정"),
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.set_option("display.width", 220)
    print(summary.to_string(index=False))
    print("key overlap with known flows:", overlap)
    print("DONE", res_dir, flush=True)


if __name__ == "__main__":
    main()
