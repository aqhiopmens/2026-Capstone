"""[탐색적, prereg §24] 2022 정상(서버 쪽 이용자)을 학습에 넣고 행동 입력으로 2022 캡처 빼기.
학습 묶음 A(2021만)·B(2021+나머지 2022 3개)·B′(B에서 같은 날 캡처 제외), 입력 base·W2·S+W2, 고정 k=10, RF, 시드 0·1·2.

Run: uv run python -m src.track_b.behavior_loco --new-run-id 2026-11-14_v1 --sunday-run-id 2026-11-16_sunday --flows-run-id 2026-11-02_v1 --xml-flows-run-id 2026-10-31_v3 --probing-run-id 2026-11-08_v1 --run-id 2026-11-17_v1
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
from src.track_b.behavior_eval import CAPS22, feats, with_w
from src.track_b.four_class import COLS, XML, assign_parts

SEEDS, BENIGN_CAP, FP_LIMIT, DET_MIN, BIG = (0, 1, 2), 5000, 0.0005, 0.50, 2000
DAY = {"XML0411": "04-11", "XML0412": "04-12", "HTTPS0412": "04-12", "HTTPS0410": "04-10"}
INPUTS = ("base", "W2", "S+W2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("new-run-id", "sunday-run-id", "flows-run-id", "xml-flows-run-id", "probing-run-id", "run-id"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    from src.common.config import DATA_DIR

    root = Path(__file__).resolve().parents[2]
    out = root / "outputs/results" / f"track_b_behavior_loco_{args.run_id}"
    if out.exists():
        raise FileExistsError("기존 결과를 덮어쓰지 않습니다")
    prereg = Path(r"C:\Users\kyle1\projects\2026-Capstone\docs\track_b_staged_prereg.md")
    p = lambda n, d: DATA_DIR / "processed" / f"{n}_{d}" / "flows.csv"
    load = lambda path: with_w(pd.read_csv(path, usecols=COLS, keep_default_na=False)).query("payload_packets > 0")
    https, xml, probing = load(p("track_b_https", args.flows_run_id)), load(p("track_b", args.xml_flows_run_id)), load(p("track_b_https_probing", args.probing_run_id))
    xml = xml.assign(label=xml.label.replace({"bruteforce_xml": XML}))
    data, _ = assign_parts(https, xml, probing)
    train21 = data[data.part == "train"].reset_index(drop=True)
    new = pd.concat([pd.read_csv(p("track_b_continuous_new", d), usecols=COLS, keep_default_na=False) for d in (args.new_run_id, args.sunday_run_id)], ignore_index=True)
    new = new[new.pcap.isin(CAPS22)]
    new = with_w(new).query("payload_packets > 0").reset_index(drop=True)
    new["cap"] = new.pcap.map(CAPS22)
    pool = pd.concat([pd.concat([g[g.label != "benign"], g[g.label == "benign"].sample(n=min(BENIGN_CAP, int((g.label == "benign").sum())), random_state=0)])
                      for _, g in new.groupby("cap")])
    print("features ready", flush=True)

    rows = []
    for cap in CAPS22.values():
        test = new[new.cap == cap]
        actual = test.label.to_numpy()
        att, ben = actual != "benign", actual == "benign"
        others = pool[pool.cap != cap]
        sets = {"A": train21, "B": pd.concat([train21, others], ignore_index=True),
                "B_prime": pd.concat([train21, others[others.cap.map(DAY) != DAY[cap]]], ignore_index=True)}
        for inp in INPUTS:
            xt = feats(test, inp)
            for tag, tr in sets.items():
                xtr, ytr = feats(tr, inp), tr.label.to_numpy()
                for seed in SEEDS:
                    pred = make_model("rf", seed=seed, workers=2).fit(xtr, ytr).predict(xt)
                    rows.append(dict(test=cap, train=tag, input=inp, seed=seed, train_rows=len(tr), attack_n=int(att.sum()), detected=int((pred[att] != "benign").sum()),
                                     type_hit=int((pred[att] == actual[att]).sum()), benign_n=int(ben.sum()), fp=int((pred[ben] != "benign").sum())))
            print("done", cap, inp, flush=True)
    res = pd.DataFrame(rows)
    out.mkdir(parents=True)
    res.to_csv(out / "behavior_loco.csv", index=False)
    crit = {}
    for (tag, inp), g in res.groupby(["train", "input"]):
        ok = all((r.detected / r.attack_n >= DET_MIN) and (r.benign_n < BIG or r.fp / r.benign_n <= FP_LIMIT) for r in g.itertuples())
        crit[f"{tag}|{inp}"] = ok
    (out / "criteria.json").write_text(json.dumps(crit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "metadata.json").write_text(json.dumps(dict(
        run_id=args.run_id, created=datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"), seeds=list(SEEDS), benign_cap=BENIGN_CAP,
        prereg_sha256=sha256_file(prereg), code_sha256={f"src/track_b/{n}.py": sha256_file(Path(__file__).with_name(f"{n}.py")) for n in ("behavior_loco", "behavior_eval", "behavior")},
        note="탐색적, prereg §24. 2022를 학습·평가 모두 사용, 대시보드 미사용"), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    s = res.groupby(["test", "input", "train"])[["attack_n", "detected", "benign_n", "fp"]].mean().round(1)
    print(s.to_string())
    print(json.dumps(crit, ensure_ascii=False))
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
