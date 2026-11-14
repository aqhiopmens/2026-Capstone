"""[탐색적] Malicious_TLS 호환성 점검 후속(prereg §14 부록): 길이 정의 변형(clip, resegment)을 HIKARI 정상 입력(또는 양쪽)에 적용했을 때
정상이 공격으로 분류되는 비율이 줄어드는지, 그리고 도메인 안(Malicious_TLS 자체 시험 행) 성능이 유지되는지 본다.

Run: uv run python -m src.track_b.mtls_compat2 --new-run-id 2026-11-14_v1 --flows-run-id 2026-11-02_v1 --xml-flows-run-id 2026-10-31_v3 --probing-run-id 2026-11-08_v1 --run-id <ID>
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
from src.track_b.variants import clip_len, resegment

SEEDS, KS = (0, 1, 2), (10, 30)
SEQ_T = [str(i) for i in range(30)]
SEQ_H = [f"seq_{i}" for i in range(30)]
SAMPLE = 100_000
TRANSFORMS = {"raw": lambda x: x, "clip": clip_len, "reseg": resegment}


def prefix(x, k):
    return np.where(np.arange(30)[None, :] < k, x, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("new-run-id", "flows-run-id", "xml-flows-run-id", "probing-run-id", "run-id"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    from src.common.config import DATA_DIR

    root = Path(__file__).resolve().parents[2]
    out = root / "outputs/results" / f"track_b_mtls_compat2_{args.run_id}"
    if out.exists():
        raise FileExistsError("기존 결과를 덮어쓰지 않습니다")
    a = DATA_DIR / "processed" / "track_a_winverify"
    d = pd.read_csv(a / "features.csv", usecols=["source_row"] + SEQ_T).merge(pd.read_csv(a / "rows.csv"), on="source_row").merge(pd.read_csv(a / "splits.csv"), on="source_row")
    known = d[d.role == "known"]

    paths = dict(https=DATA_DIR / "processed" / f"track_b_https_{args.flows_run_id}" / "flows.csv",
                 xml=DATA_DIR / "processed" / f"track_b_{args.xml_flows_run_id}" / "flows.csv",
                 probing=DATA_DIR / "processed" / f"track_b_https_probing_{args.probing_run_id}" / "flows.csv")
    load = lambda p: pd.read_csv(p, usecols=COLS, keep_default_na=False).query("payload_packets > 0")
    https, xml, probing = (load(paths[n]) for n in ("https", "xml", "probing"))
    xml = xml.assign(label=xml.label.replace({"bruteforce_xml": XML}))
    data, _ = assign_parts(https, xml, probing)
    sel = data[(data.part == "test") & (data.label == "benign")]
    new = pd.read_csv(DATA_DIR / "processed" / f"track_b_continuous_new_{args.new_run_id}" / "flows.csv", keep_default_na=False)
    new = new[(new.payload_packets > 0) & (new.label == "benign")]
    rng = np.random.default_rng(0)
    scopes = {"selection": sel[SEQ_H].to_numpy().astype(int)}
    for cap, short in SHORT.items():
        x = new[new.pcap == cap][SEQ_H].to_numpy().astype(int)
        if len(x) > SAMPLE:
            x = x[rng.choice(len(x), SAMPLE, replace=False)]
        scopes[short] = x

    res = []
    for seed in SEEDS:
        tr = known[known[f"pattern_group_{seed}"] == "train"]
        te = known[known[f"pattern_group_{seed}"] == "test"]
        x_tr, y_tr, x_te, y_te = tr[SEQ_T].to_numpy(), tr.Label.to_numpy(), te[SEQ_T].to_numpy(), te.Label.to_numpy()
        for name, fn in TRANSFORMS.items():
            for side in (("eval_only", "both") if name != "raw" else ("eval_only",)):
                xt_tr = fn(x_tr) if side == "both" else x_tr
                xt_te = fn(x_te) if side == "both" else x_te
                for k in KS:
                    model = make_model("rf", seed=seed, workers=2).fit(prefix(xt_tr, k), y_tr)
                    p_te = model.predict(prefix(xt_te, k))
                    ben, atk = y_te == "benign", y_te != "benign"
                    res.append(dict(seed=seed, transform=name, side=side, k=k, scope="mtls_test", benign_n=int(ben.sum()), rate=float((p_te[ben] != "benign").mean()),
                                    in_domain_attack_rate=float((p_te[atk] != "benign").mean())))
                    for scope, x in scopes.items():
                        p = model.predict(prefix(fn(x), k))
                        res.append(dict(seed=seed, transform=name, side=side, k=k, scope=scope, benign_n=len(x), rate=float((p != "benign").mean()), in_domain_attack_rate=np.nan))
                    print("done", seed, name, side, k, flush=True)
    out.mkdir(parents=True)
    res = pd.DataFrame(res)
    res.to_csv(out / "compat2.csv", index=False)
    dom = res[res.scope == "mtls_test"].groupby(["transform", "side", "k"]).in_domain_attack_rate.min().rename("min_in_domain_attack_rate")
    big = res[(res.scope != "mtls_test")]
    summ = big.groupby(["transform", "side", "k", "scope"]).rate.agg(["mean", "max"]).reset_index()
    summ.to_csv(out / "summary.csv", index=False)
    (out / "metadata.json").write_text(json.dumps(dict(run_id=args.run_id, seeds=list(SEEDS), ks=list(KS), sample=SAMPLE, note="탐색적, prereg §14 부록",
                                                       code_sha256={"src/track_b/mtls_compat2.py": sha256_file(Path(__file__)), "src/track_b/variants.py": sha256_file(Path(__file__).with_name("variants.py"))}),
                                          ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.set_option("display.width", 230)
    print(summ.pivot_table(index=["transform", "side", "k"], columns="scope", values="max").round(4).to_string())
    print(dom.to_string())
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
