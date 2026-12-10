"""[탐색적] 입력 변형(prereg §13) 비교: 고정 k=5·10·20, 시드 0,1,2, argmax(τ=0)로 선택 자료와 새 pcap 4개의 탐지·오탐을 센다.
새 pcap을 본 뒤 하는 탐색이며 §10 판정을 바꾸지 않는다.

Run: uv run python -m src.track_b.variant_run --new-run-id 2026-11-14_v1 --flows-run-id 2026-11-02_v1 --xml-flows-run-id 2026-10-31_v3 --probing-run-id 2026-11-08_v1 --run-id <ID>
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.results import sha256_file
from src.track_b.continuous_curve import SHORT
from src.track_b.continuous_eval import load_train
from src.track_b.four_class import COLS, XML, assign_parts
from src.track_b.staged import LABELS, fit_proba
from src.track_b.variants import VARIANTS, transform

SEEDS, KS = (0, 1, 2), (5, 10, 20)
SEQ = [f"seq_{i}" for i in range(30)]


def count(pred, actual, mask):
    p, a = pred[mask], actual[mask]
    ben, atk = a == "benign", a != "benign"
    alarm = p != "benign"
    return dict(benign_n=int(ben.sum()), fp=int((ben & alarm).sum()), attack_n=int(atk.sum()), detected=int((atk & alarm).sum()), type_hit=int((atk & (p == a)).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("new-run-id", "flows-run-id", "xml-flows-run-id", "probing-run-id", "run-id"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    from src.common.config import DATA_DIR

    root = Path(__file__).resolve().parents[2]
    out = root / "outputs/results" / f"track_b_variants_{args.run_id}"
    if out.exists():
        raise FileExistsError("기존 변형 결과를 덮어쓰지 않습니다")
    paths = dict(https=DATA_DIR / "processed" / f"track_b_https_{args.flows_run_id}" / "flows.csv",
                 xml=DATA_DIR / "processed" / f"track_b_{args.xml_flows_run_id}" / "flows.csv",
                 probing=DATA_DIR / "processed" / f"track_b_https_probing_{args.probing_run_id}" / "flows.csv")
    load = lambda p: pd.read_csv(p, usecols=COLS, keep_default_na=False).query("payload_packets > 0")
    https, xml, probing = (load(paths[n]) for n in ("https", "xml", "probing"))
    xml = xml.assign(label=xml.label.replace({"bruteforce_xml": XML}))
    data, _ = assign_parts(https, xml, probing)
    train, sel = data[data.part == "train"].reset_index(drop=True), data[data.part == "test"].reset_index(drop=True)
    new = pd.read_csv(DATA_DIR / "processed" / f"track_b_continuous_new_{args.new_run_id}" / "flows.csv", keep_default_na=False)
    new = new[new.payload_packets > 0].reset_index(drop=True)
    raw_train, raw_sel, raw_new = train[SEQ].to_numpy(), sel[SEQ].to_numpy(), new[SEQ].to_numpy().astype(int)
    y_train = train.label.to_numpy()
    sel_actual, new_actual = sel.label.to_numpy(), new.label.to_numpy()
    sel_scopes = {"sel_all": np.ones(len(sel), bool),
                  "sel_new_victim": (sel.source == "https_0416_new_victim").to_numpy(),
                  "sel_without_new_victim": (sel.source != "https_0416_new_victim").to_numpy()}
    new_pcap = new.pcap.to_numpy()
    new_scopes = {SHORT[c]: new_pcap == c for c in SHORT}
    rows = []
    labels = np.array(LABELS, dtype=object)
    for variant in VARIANTS:
        for k in KS:
            xtr, xsel, xnew = transform(raw_train, k, variant), transform(raw_sel, k, variant), transform(raw_new, k, variant)
            for seed in SEEDS:
                both = fit_proba(seed, xtr, y_train, np.vstack([xsel, xnew]))
                pred = labels[both.argmax(axis=1)]
                psel, pnew = pred[:len(sel)], pred[len(sel):]
                for scope, m in sel_scopes.items():
                    rows.append(dict(variant=variant, k=k, seed=seed, scope=scope, **count(psel, sel_actual, m)))
                for scope, m in new_scopes.items():
                    rows.append(dict(variant=variant, k=k, seed=seed, scope=scope, **count(pnew, new_actual, m)))
            print("done", variant, k, flush=True)
    out.mkdir(parents=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "variants.csv", index=False)
    res["det_rate"] = res.detected / res.attack_n.where(res.attack_n > 0)
    mean = res.groupby(["variant", "k", "scope"]).agg(det_rate=("det_rate", "mean"), fp=("fp", "mean"), benign_n=("benign_n", "first"), attack_n=("attack_n", "first")).reset_index()
    mean.to_csv(out / "variants_mean.csv", index=False)

    # 사전 해석 기준(prereg §13), k별로 평가
    verdict = []
    same_env = ["SCAN1659", "sel_without_new_victim"]
    all_scopes = list(sel_scopes) + list(new_scopes)
    for k in KS:
        base = mean[(mean.variant == "base") & (mean.k == k)].set_index("scope")
        for v in ("A", "B"):
            cur = mean[(mean.variant == v) & (mean.k == k)].set_index("scope")
            safe = all((base.det_rate[s] - cur.det_rate[s]) <= 0.01 for s in same_env) and all(cur.fp[s] <= base.fp[s] for s in all_scopes)
            gain_nv = float(cur.det_rate["sel_new_victim"] - base.det_rate["sel_new_victim"])
            gains_2022 = {s: float(cur.det_rate[s] - base.det_rate[s]) for s in ("XML0411", "XML0412", "HTTPS0412")}
            verdict.append(dict(k=k, variant=v, safe=bool(safe), new_victim_gain=gain_nv, gains_2022=gains_2022,
                                a_server_dependence=bool(safe and gain_nv >= 0.20), b_2022_improve=bool(safe and max(gains_2022.values()) >= 0.20)))
    pd.DataFrame(verdict).to_csv(out / "criteria.csv", index=False)
    (out / "metadata.json").write_text(json.dumps(dict(run_id=args.run_id, variants=list(VARIANTS), ks=list(KS), seeds=list(SEEDS),
                                                       inputs={n: sha256_file(p) for n, p in paths.items()}, new_flows_sha256=sha256_file(DATA_DIR / "processed" / f"track_b_continuous_new_{args.new_run_id}" / "flows.csv"),
                                                       code_sha256={f"src/track_b/{n}.py": sha256_file(Path(__file__).with_name(f"{n}.py")) for n in ("variant_run", "variants")},
                                                       note="탐색적. argmax(τ=0). 기준은 prereg §13"), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    print(mean[mean.k == 10].pivot(index="scope", columns="variant", values="det_rate").round(3).to_string())
    print(mean[mean.k == 10].pivot(index="scope", columns="variant", values="fp").round(1).to_string())
    print(pd.DataFrame(verdict).to_string(index=False))
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
