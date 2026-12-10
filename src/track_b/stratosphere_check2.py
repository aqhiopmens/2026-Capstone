"""[탐색적] stratosphere_check 후속: Zeek ssl.log와 연결을 맞춰 TLS로 확인된 연결과 그렇지 않은 연결을 나눠 두 모델의 분류를 다시 센다.
매칭 키: (클라이언트 포트, 서버 IP, 서버 포트). Zeek가 TLS 핸드셰이크를 기록한 연결 = TLS 확인.

Run: uv run python -m src.track_b.stratosphere_check2 --pcap <pcap> --ssl-log <ssl.log> --flows-run-id ... --xml-flows-run-id ... --probing-run-id ... --run-id <ID>
"""

import argparse
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.models import make_model
from src.track_b.continuous_eval import load_train
from src.track_b.four_class import features
from src.track_b.staged import LABELS, fit_proba
from src.track_b.stratosphere_check import INFECTED, SEQ, SEQ_T, extract


def read_zeek(path):
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    fields = next(l for l in lines if l.startswith("#fields")).split("\t")[1:]
    rows = [l.split("\t") for l in lines if l and not l.startswith("#")]
    return pd.DataFrame(rows, columns=fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pcap", "ssl-log", "flows-run-id", "xml-flows-run-id", "probing-run-id", "run-id"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    from src.common.config import DATA_DIR

    root = Path(__file__).resolve().parents[2]
    out = root / "outputs/results" / f"track_b_stratosphere_check2_{args.run_id}"
    if out.exists():
        raise FileExistsError("기존 결과를 덮어쓰지 않습니다")
    df = extract(Path(args.pcap))
    df = df[(df.client_ip == INFECTED) & (df.payload_packets > 0)].reset_index(drop=True)
    ssl = read_zeek(args.ssl_log)
    key = lambda p, h, r: f"{int(p)}|{h}|{int(r)}"
    ssl_keys = set(key(p, h, r) for p, h, r in zip(ssl["id.orig_p"], ssl["id.resp_h"], ssl["id.resp_p"]))
    df["tls_confirmed"] = [key(p, h, r) in ssl_keys for p, h, r in zip(df.client_port, df.server_ip, df.port)]
    established = dict(zip([key(p, h, r) for p, h, r in zip(ssl["id.orig_p"], ssl["id.resp_h"], ssl["id.resp_p"])], ssl.established))
    df["established"] = [established.get(key(p, h, r), "") for p, h, r in zip(df.client_port, df.server_ip, df.port)]
    x = df[SEQ].to_numpy().astype(int)

    train, _ = load_train(Namespace(flows_run_id=args.flows_run_id, xml_flows_run_id=args.xml_flows_run_id, probing_run_id=args.probing_run_id), DATA_DIR)
    preds = {}
    for k in (10,):
        proba = fit_proba(0, features(train, k, "seq"), train.label.to_numpy(), features(df, k, "seq"))
        preds[f"hikari_k{k}"] = np.array(LABELS, dtype=object)[proba.argmax(axis=1)]
    a = DATA_DIR / "processed" / "track_a_winverify"
    d = pd.read_csv(a / "features.csv", usecols=["source_row"] + SEQ_T).merge(pd.read_csv(a / "rows.csv"), on="source_row").merge(pd.read_csv(a / "splits.csv"), on="source_row")
    tr = d[(d.role == "known") & (d.pattern_group_0 == "train")]
    for k in (10, 30):
        model = make_model("rf", seed=0, workers=2).fit(np.where(np.arange(30)[None, :] < k, tr[SEQ_T].to_numpy(), 0), tr.Label.to_numpy())
        preds[f"mtls_k{k}"] = model.predict(np.where(np.arange(30)[None, :] < k, x, 0))
    res = dict(flows=len(df), zeek_ssl_rows=len(ssl), tls_confirmed=int(df.tls_confirmed.sum()), not_tls=int((~df.tls_confirmed).sum()),
               established_counts=df[df.tls_confirmed].established.value_counts().to_dict(),
               payload_packets_median_tls=float(df[df.tls_confirmed].payload_packets.median()), payload_packets_median_other=float(df[~df.tls_confirmed].payload_packets.median()),
               ports_tls=df[df.tls_confirmed].port.value_counts().to_dict(), ports_other=df[~df.tls_confirmed].port.value_counts().to_dict())
    for name, p in preds.items():
        res[name] = {"tls_confirmed": pd.Series(p[df.tls_confirmed.to_numpy()]).value_counts().to_dict(), "other": pd.Series(p[~df.tls_confirmed.to_numpy()]).value_counts().to_dict()}
    out.mkdir(parents=True)
    (out / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
