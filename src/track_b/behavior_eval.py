"""[prereg §21] 행동·모양 입력 평가: S(로그 모양), W(행동), S+W, 기준선 base(v2 원본 seq). 2021 v2 학습 행으로 학습,
고정 k=10, RF, 시드 0·1·2, argmax. 평가: 2021 선택 자료(v2 시험·새 피해자·SCANCMS)와 2022 캡처 4개(이미 본 자료, 한 번만).
행동 입력은 payload 0 연결을 포함한 각 pcap의 모든 443 연결로 계산한다.

Run: uv run python -m src.track_b.behavior_eval --new-run-id 2026-11-14_v1 --sunday-run-id 2026-11-16_sunday --flows-run-id 2026-11-02_v1 --xml-flows-run-id 2026-10-31_v3 --probing-run-id 2026-11-08_v1 --run-id 2026-11-17_v1
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.common.models import make_model
from src.common.results import sha256_file
from src.track_b.behavior import C_COLS, W2_COLS, W_COLS, client_features, log_shape, w2_features, window_features
from src.track_b.four_class import ATTACKS, COLS, XML, assign_parts
from src.track_b.robust_inputs import make_input

K, SEEDS = 10, (0, 1, 2)
SEQ = [f"seq_{i}" for i in range(30)]
CAPS22 = {"Monday_2022-04-11_0622_BRUTEFORCE_XML_150s.pcap": "XML0411", "Tuesday_2022-04-12_1418_BRUTEFORCE_XML_169s.pcap": "XML0412",
          "Tuesday_2022-04-12_0554_BRUTEFORCE_HTTPS_169s.pcap": "HTTPS0412", "Sunday_2022-04-10_2335_BRUTEFORCE_HTTPS_150s.pcap": "HTTPS0410"}
SCANCMS, NEW_VICTIM = "Sunday_2021-05-02_1659.pcap", "https_0416_new_victim"
FP_LIMIT, DROP, DET_MIN, BIG = 0.0005, 0.01, 0.50, 2000
MODELS = ("base", "S", "W", "S+W")


def with_w(df):
    df = df.reset_index(drop=True)
    w = window_features(df)
    w2 = w2_features(df, w).add_prefix("w2_")
    return pd.concat([df, w, w2, client_features(df)], axis=1)


def feats(df, model):
    raw = df[SEQ].to_numpy().astype(int)
    if model == "base":
        return make_input(raw, K, "base")
    s, w, w2 = log_shape(raw, K), df[W_COLS].to_numpy(), df[["w2_" + c for c in W2_COLS]].to_numpy()
    c = df[C_COLS].to_numpy()
    return {"S": s, "W": w, "S+W": np.hstack([s, w]), "W2": w2, "S+W2": np.hstack([s, w2]), "C": c, "S+C": np.hstack([s, c]),
            "C3": df[["c_dup", "c_div", "c_resp_cv"]].to_numpy(),  # §27
            "S+C3": np.hstack([s, df[["c_dup", "c_div", "c_resp_cv"]].to_numpy()])}[model]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("new-run-id", "sunday-run-id", "flows-run-id", "xml-flows-run-id", "probing-run-id", "run-id"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--models", default=",".join(MODELS), help="쉼표 구분(base는 항상 포함). §22는 W2,S+W2")
    args = parser.parse_args()
    models = ["base"] + [m for m in args.models.split(",") if m != "base"]
    from src.common.config import DATA_DIR

    root = Path(__file__).resolve().parents[2]
    out = root / "outputs/results" / f"track_b_behavior_{args.run_id}"
    if out.exists():
        raise FileExistsError("기존 결과를 덮어쓰지 않습니다")
    prereg = Path(r"C:\Users\kyle1\projects\2026-Capstone\docs\track_b_staged_prereg.md")
    paths = dict(https=DATA_DIR / "processed" / f"track_b_https_{args.flows_run_id}" / "flows.csv",
                 xml=DATA_DIR / "processed" / f"track_b_{args.xml_flows_run_id}" / "flows.csv",
                 probing=DATA_DIR / "processed" / f"track_b_https_probing_{args.probing_run_id}" / "flows.csv",
                 new=DATA_DIR / "processed" / f"track_b_continuous_new_{args.new_run_id}" / "flows.csv",
                 sunday=DATA_DIR / "processed" / f"track_b_continuous_new_{args.sunday_run_id}" / "flows.csv")
    load = lambda p: with_w(pd.read_csv(p, usecols=COLS, keep_default_na=False)).query("payload_packets > 0")
    https, xml, probing = (load(paths[n]) for n in ("https", "xml", "probing"))
    print("W 2021 done", flush=True)
    xml = xml.assign(label=xml.label.replace({"bruteforce_xml": XML}))
    data, _ = assign_parts(https, xml, probing)
    train, sel = data[data.part == "train"].reset_index(drop=True), data[data.part == "test"].reset_index(drop=True)
    new = pd.concat([pd.read_csv(paths[n], usecols=COLS, keep_default_na=False) for n in ("new", "sunday")], ignore_index=True)
    new = with_w(new).query("payload_packets > 0").reset_index(drop=True)
    print("W new done", flush=True)
    evals = {"v2_safe": sel[sel.source != NEW_VICTIM], "new_victim": sel[sel.source == NEW_VICTIM], "scancms": new[new.pcap == SCANCMS]}
    for pcap, short in CAPS22.items():
        evals[short] = new[new.pcap == pcap]

    rows = []
    for model in models:
        xtr, ytr = feats(train, model), train.label.to_numpy()
        xte = {k: feats(v, model) for k, v in evals.items()}
        for seed in SEEDS:
            clf = make_model("rf", seed=seed, workers=2).fit(xtr, ytr)
            for name, df in evals.items():
                pred, actual = clf.predict(xte[name]), df.label.to_numpy()
                ben, att = actual == "benign", actual != "benign"
                rows.append(dict(model=model, seed=seed, slice=name, attack_n=int(att.sum()), detected=int((pred[att] != "benign").sum()),
                                 type_hit=int((pred[att] == actual[att]).sum()), benign_n=int(ben.sum()), fp=int((pred[ben] != "benign").sum()),
                                 **{f"det_{c}": int((pred[actual == c] != "benign").sum()) for c in ATTACKS}, **{f"n_{c}": int((actual == c).sum()) for c in ATTACKS}))
            print("done", model, seed, flush=True)
    res = pd.DataFrame(rows)
    out.mkdir(parents=True)
    res.to_csv(out / "behavior.csv", index=False)

    def get(model, seed, slc):
        return res[(res.model == model) & (res.seed == seed) & (res.slice == slc)].iloc[0]

    crit = {}
    for model in models[1:]:
        per = []
        for seed in SEEDS:
            r22 = {c: get(model, seed, c) for c in CAPS22.values()}
            det22 = {c: r.detected / r.attack_n for c, r in r22.items()}
            fp_big = {c: r.fp / r.benign_n for c, r in r22.items() if r.benign_n >= BIG}
            b, m = get("base", seed, "v2_safe"), get(model, seed, "v2_safe")
            drops = {c: b[f"det_{c}"] / b[f"n_{c}"] - m[f"det_{c}"] / m[f"n_{c}"] for c in ATTACKS}
            ok = all(v >= DET_MIN for v in det22.values()) and all(v <= FP_LIMIT for v in fp_big.values()) \
                and all(v <= DROP for v in drops.values()) and m.fp / m.benign_n <= FP_LIMIT
            per.append(dict(seed=seed, det22=det22, fp22_big=fp_big, drops21=drops, fp21=m.fp / m.benign_n, ok=ok))
        crit[model] = dict(works=all(p["ok"] for p in per), mean_det22=float(np.mean([np.mean(list(p["det22"].values())) for p in per])), per_seed=per)
    working = sorted([m for m in crit if crit[m]["works"]], key=lambda m: -crit[m]["mean_det22"])
    (out / "criteria.json").write_text(json.dumps(dict(working=working, candidates=crit), ensure_ascii=False, indent=2, default=float) + "\n", encoding="utf-8")
    (out / "metadata.json").write_text(json.dumps(dict(
        run_id=args.run_id, created=datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"), k=K, seeds=list(SEEDS),
        prereg_sha256=sha256_file(prereg), inputs={n: sha256_file(p) for n, p in paths.items()},
        code_sha256={f"src/track_b/{n}.py": sha256_file(Path(__file__).with_name(f"{n}.py")) for n in ("behavior_eval", "behavior", "robust_inputs")},
        note="prereg §21. 2022는 이미 본 자료, 한 번만 평가"), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    s = res.groupby(["model", "slice"])[["attack_n", "detected", "type_hit", "benign_n", "fp"]].mean().round(1)
    print(s.to_string())
    print(json.dumps({m: dict(works=v["works"], mean_det22=v["mean_det22"]) for m, v in crit.items()}, ensure_ascii=False), working)
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
