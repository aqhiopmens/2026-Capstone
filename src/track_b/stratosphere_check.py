"""[탐색적] Stratosphere CTU-Malware-Capture-Botnet-153-1(Dridex) pcap을 우리 추출기로 읽어 길이 정의를 비교하고 두 모델이 어떻게 분류하는지 본다.
감염 호스트 10.0.2.104의 TLS 포트 연결(443·444·8143)을 모두 C&C로 가정한다(Zeek ssl.log의 SNI가 전부 비어 있음). 가정이므로 정확도가 아니라 분포 점검이다.

Run: uv run python -m src.track_b.stratosphere_check --pcap <경로> --flows-run-id 2026-11-02_v1 --xml-flows-run-id 2026-10-31_v3 --probing-run-id 2026-11-08_v1 --run-id <ID>
"""

import argparse
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.models import make_model
from src.track_b import pcap_flows
from src.track_b.continuous_eval import load_train
from src.track_b.four_class import features
from src.track_b.staged import LABELS, fit_proba

PORTS = (443, 444, 8143)
INFECTED = "10.0.2.104"
SEQ = [f"seq_{i}" for i in range(30)]
SEQ_T = [str(i) for i in range(30)]


def extract(path):
    rows = []
    for port in PORTS:
        pcap_flows.SERVER_PORT = port  # 모듈 전역을 바꿔 포트별로 읽는다(추출기 파일은 수정하지 않음)
        flows, _, _ = pcap_flows.assemble_flows(str(path))
        for i, f in enumerate(flows):
            row = dict(port=port, flow_id=i, client_ip=f.client_ip, client_port=f.client_port, start_ts=f.start_ts, server_ip=f.server_ip, payload_packets=f.payload_packets, midstream=int(f.midstream))
            padded = list(f.seq) + [0] * (30 - len(f.seq))
            row.update({f"seq_{j}": padded[j] for j in range(30)})
            rows.append(row)
    pcap_flows.SERVER_PORT = 443
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pcap", "flows-run-id", "xml-flows-run-id", "probing-run-id", "run-id"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    from src.common.config import DATA_DIR

    root = Path(__file__).resolve().parents[2]
    out = root / "outputs/results" / f"track_b_stratosphere_check_{args.run_id}"
    if out.exists():
        raise FileExistsError("기존 결과를 덮어쓰지 않습니다")
    df = extract(Path(args.pcap))
    df = df[(df.client_ip == INFECTED) & (df.payload_packets > 0)].reset_index(drop=True)
    x = df[SEQ].to_numpy().astype(int)
    mag = np.abs(x[x != 0])
    big = mag[mag > 1000]
    summary = dict(flows_by_port=df.port.value_counts().to_dict(), n=len(df), midstream=int(df.midstream.sum()),
                   payload_packets_median=float(df.payload_packets.median()), first_packet_top=df.seq_0.value_counts(normalize=True).head(5).round(3).to_dict(),
                   second_packet_top=df.seq_1.value_counts(normalize=True).head(5).round(3).to_dict(), over_1514=float((mag > 1514).mean()),
                   mss_multiples={str(q): float((big % q == 0).mean()) for q in (1428, 1448, 1460)} if len(big) else {})

    # HIKARI 4클래스 RF(v2 학습 입력, 시드 0)
    train, _ = load_train(Namespace(flows_run_id=args.flows_run_id, xml_flows_run_id=args.xml_flows_run_id, probing_run_id=args.probing_run_id), DATA_DIR)
    hik = {}
    for k in (5, 10, 20):
        proba = fit_proba(0, features(train, k, "seq"), train.label.to_numpy(), features(df, k, "seq"))
        pred = np.array(LABELS, dtype=object)[proba.argmax(axis=1)]
        hik[f"k{k}"] = pd.Series(pred).value_counts().to_dict()
    # Malicious_TLS 13종 RF(트랙 A 패턴 그룹 학습 행, 시드 0)
    a = DATA_DIR / "processed" / "track_a_winverify"
    d = pd.read_csv(a / "features.csv", usecols=["source_row"] + SEQ_T).merge(pd.read_csv(a / "rows.csv"), on="source_row").merge(pd.read_csv(a / "splits.csv"), on="source_row")
    tr = d[(d.role == "known") & (d.pattern_group_0 == "train")]
    mt = {}
    for k in (10, 30):
        xt = np.where(np.arange(30)[None, :] < k, tr[SEQ_T].to_numpy(), 0)
        model = make_model("rf", seed=0, workers=2).fit(xt, tr.Label.to_numpy())
        pred = model.predict(np.where(np.arange(30)[None, :] < k, x, 0))
        mt[f"k{k}"] = pd.Series(pred).value_counts().to_dict()
    out.mkdir(parents=True)
    res = dict(summary=summary, hikari_pred=hik, mtls_pred=mt, note="탐색적. 감염 호스트의 TLS 포트 연결을 전부 C&C로 가정, Dridex 라벨은 Stratosphere 설명(Probable name: Dridex)")
    (out / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
