"""Malicious_TLS 모델(CSV 학습)의 pcap 호환성 교차 점검(prereg §14): HIKARI 정상 TLS 연결을 넣었을 때 공격 클래스로 분류되는 비율.
점수가 아니라 교차 입력 점검이며 트랙 A 산출물은 읽기만 한다.

Run: uv run python -m src.track_b.mtls_compat --new-run-id 2026-11-14_v1 --flows-run-id 2026-11-02_v1 --xml-flows-run-id 2026-10-31_v3 --probing-run-id 2026-11-08_v1 --run-id <ID>
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.models import make_model
from src.common.results import sha256_file
from src.track_b.continuous_curve import SHORT
from src.track_b.four_class import COLS, XML, assign_parts

SEEDS, KS = (0, 1, 2), (10, 30)
SEQ_T = [str(i) for i in range(30)]
SEQ_H = [f"seq_{i}" for i in range(30)]
LIMIT = 0.001


def prefix(x, k):
    return np.where(np.arange(30)[None, :] < k, x, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("new-run-id", "flows-run-id", "xml-flows-run-id", "probing-run-id", "run-id"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    from src.common.config import DATA_DIR

    root = Path(__file__).resolve().parents[2]
    out = root / "outputs/results" / f"track_b_mtls_compat_{args.run_id}"
    if out.exists():
        raise FileExistsError("기존 호환성 점검 결과를 덮어쓰지 않습니다")
    a = DATA_DIR / "processed" / "track_a_winverify"
    feats = pd.read_csv(a / "features.csv", usecols=["source_row"] + SEQ_T)
    rows = pd.read_csv(a / "rows.csv")
    splits = pd.read_csv(a / "splits.csv")
    d = feats.merge(rows, on="source_row").merge(splits, on="source_row")
    known = d[d.role == "known"]

    paths = dict(https=DATA_DIR / "processed" / f"track_b_https_{args.flows_run_id}" / "flows.csv",
                 xml=DATA_DIR / "processed" / f"track_b_{args.xml_flows_run_id}" / "flows.csv",
                 probing=DATA_DIR / "processed" / f"track_b_https_probing_{args.probing_run_id}" / "flows.csv")
    load = lambda p: pd.read_csv(p, usecols=COLS, keep_default_na=False).query("payload_packets > 0")
    https, xml, probing = (load(paths[n]) for n in ("https", "xml", "probing"))
    xml = xml.assign(label=xml.label.replace({"bruteforce_xml": XML}))
    data, _ = assign_parts(https, xml, probing)
    sel = data[(data.part == "test") & (data.label == "benign")].reset_index(drop=True)
    new = pd.read_csv(DATA_DIR / "processed" / f"track_b_continuous_new_{args.new_run_id}" / "flows.csv", keep_default_na=False)
    new = new[(new.payload_packets > 0) & (new.label == "benign")].reset_index(drop=True)
    scopes = {"selection": sel[SEQ_H].to_numpy().astype(int)}
    for cap, short in SHORT.items():
        scopes[short] = new[new.pcap == cap][SEQ_H].to_numpy().astype(int)

    res, pred_dist = [], []
    for seed in SEEDS:
        tr = known[known[f"pattern_group_{seed}"] == "train"]
        x_tr, y_tr = tr[SEQ_T].to_numpy(), tr.Label.to_numpy()
        for k in KS:
            model = make_model("rf", seed=seed, workers=2).fit(prefix(x_tr, k), y_tr)
            for scope, x in scopes.items():
                p = model.predict(prefix(x, k))
                atk = p != "benign"
                res.append(dict(seed=seed, k=k, scope=scope, benign_n=len(x), predicted_attack=int(atk.sum()), rate=float(atk.mean())))
                for lab, c in pd.Series(p[atk]).value_counts().items():
                    pred_dist.append(dict(seed=seed, k=k, scope=scope, predicted=lab, rows=int(c)))
            print("done", seed, k, flush=True)
    out.mkdir(parents=True)
    res = pd.DataFrame(res)
    res.to_csv(out / "compat.csv", index=False)
    pd.DataFrame(pred_dist).to_csv(out / "predicted_attack_classes.csv", index=False)
    big = res[res.benign_n >= 1000]
    passed = bool((big.rate <= LIMIT).all())
    (out / "verdict.json").write_text(json.dumps(dict(limit=LIMIT, passed=passed, worst=big.sort_values("rate").tail(3).to_dict("records"), note="prereg §14"), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "metadata.json").write_text(json.dumps(dict(run_id=args.run_id, seeds=list(SEEDS), ks=list(KS), track_a_inputs={f: sha256_file(a / f) for f in ("features.csv", "rows.csv", "splits.csv")},
                                                       new_flows_sha256=sha256_file(DATA_DIR / "processed" / f"track_b_continuous_new_{args.new_run_id}" / "flows.csv"),
                                                       code_sha256={"src/track_b/mtls_compat.py": sha256_file(Path(__file__))}), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.set_option("display.width", 220)
    print(res.pivot_table(index="scope", columns=["k", "seed"], values="rate").round(5).to_string())
    print("passed", passed)
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
