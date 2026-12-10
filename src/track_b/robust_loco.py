"""[탐색적, prereg §20] 2022 캡처 하나씩 빼기: A = 2021만, B = 2021 + 나머지 2022 캡처 3개(공격 전부, 정상 캡처당 최대 5,000).
같은 시험 연결(빼낸 캡처의 payload 있는 연결 전부)에 고정 k=10, 원본 seq, RF, 시드 0·1·2, argmax로 적용한다. 이미 본 캡처를 쓴 탐색이다.

Run: uv run python -m src.track_b.robust_loco --new-run-id 2026-11-14_v1 --sunday-run-id 2026-11-16_sunday --cont-run-id 2026-11-14_v1 --flows-run-id 2026-11-02_v1 --xml-flows-run-id 2026-10-31_v3 --probing-run-id 2026-11-08_v1 --run-id 2026-11-16_v1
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
from src.track_b.robust_cont import SEQ, selection_rows
from src.track_b.robust_inputs import make_input

K, SEEDS, BENIGN_CAP = 10, (0, 1, 2), 5000
CAPS = {"Monday_2022-04-11_0622_BRUTEFORCE_XML_150s.pcap": "XML0411", "Tuesday_2022-04-12_1418_BRUTEFORCE_XML_169s.pcap": "XML0412",
        "Tuesday_2022-04-12_0554_BRUTEFORCE_HTTPS_169s.pcap": "HTTPS0412", "Sunday_2022-04-10_2335_BRUTEFORCE_HTTPS_150s.pcap": "HTTPS0410"}
KEY = ["client_ip", "client_port", "server_ip", "start_ts"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("new-run-id", "sunday-run-id", "cont-run-id", "flows-run-id", "xml-flows-run-id", "probing-run-id", "run-id"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    from src.common.config import DATA_DIR

    root = Path(__file__).resolve().parents[2]
    out = root / "outputs/results" / f"track_b_robust_loco_{args.run_id}"
    if out.exists():
        raise FileExistsError("기존 결과를 덮어쓰지 않습니다")
    prereg = Path(r"C:\Users\kyle1\projects\2026-Capstone\docs\track_b_staged_prereg.md")
    train21, _, _, _ = selection_rows(args, DATA_DIR)
    paths = [DATA_DIR / "processed" / f"track_b_continuous_new_{args.new_run_id}" / "flows.csv",
             DATA_DIR / "processed" / f"track_b_continuous_new_{args.sunday_run_id}" / "flows.csv"]
    cols = ["pcap", "label", "payload_packets"] + KEY + SEQ
    f22 = pd.concat([pd.read_csv(p, usecols=cols, keep_default_na=False) for p in paths], ignore_index=True)
    f22 = f22[f22.pcap.isin(CAPS) & (f22.payload_packets > 0)].reset_index(drop=True)
    f22["cap"] = f22.pcap.map(CAPS)
    # 학습 추가분: 공격 전부 + 정상 캡처당 최대 5,000(시드 0)
    pool = pd.concat([pd.concat([g[g.label != "benign"], g[g.label == "benign"].sample(n=min(BENIGN_CAP, (g.label == "benign").sum()), random_state=0)])
                      for _, g in f22.groupby("cap")])
    x21, y21 = make_input(train21[SEQ].to_numpy().astype(int), K, "base"), train21.label.to_numpy()

    rows, folds = [], []
    for cap in CAPS.values():
        test = f22[f22.cap == cap].reset_index(drop=True)
        add = pool[pool.cap != cap]
        tkeys = set(map(tuple, test[KEY].astype(str).to_numpy()))
        dup = add[KEY].astype(str).apply(tuple, axis=1).isin(tkeys)
        add = add[~dup]
        xb = np.vstack([x21, make_input(add[SEQ].to_numpy().astype(int), K, "base")])
        yb = np.concatenate([y21, add.label.to_numpy()])
        xt, actual = make_input(test[SEQ].to_numpy().astype(int), K, "base"), test.label.to_numpy()
        att, ben = actual != "benign", actual == "benign"
        same_type = sorted(add[add.label == actual[att][0]].cap.unique()) if att.any() else []
        folds.append(dict(test=cap, add_rows=len(add), add_attack=int((add.label != "benign").sum()), add_benign=int((add.label == "benign").sum()),
                          dup_removed=int(dup.sum()), same_type_in_add=same_type, add_caps=sorted(add.cap.unique())))
        for model, (x, y) in (("A_2021", (x21, y21)), ("B_2021+2022", (xb, yb))):
            for seed in SEEDS:
                pred = make_model("rf", seed=seed, workers=2).fit(x, y).predict(xt)
                rows.append(dict(test=cap, model=model, seed=seed, attack_n=int(att.sum()), detected=int((pred[att] != "benign").sum()),
                                 type_hit=int((pred[att] == actual[att]).sum()), benign_n=int(ben.sum()), fp=int((pred[ben] != "benign").sum())))
                print(rows[-1], flush=True)
    res = pd.DataFrame(rows)
    out.mkdir(parents=True)
    res.to_csv(out / "loco.csv", index=False)
    pd.DataFrame(folds).to_csv(out / "folds.csv", index=False)
    (out / "metadata.json").write_text(json.dumps(dict(
        run_id=args.run_id, created=datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"), k=K, seeds=list(SEEDS), benign_cap=BENIGN_CAP,
        prereg_sha256=sha256_file(prereg), flows_sha256=[sha256_file(p) for p in paths],
        code_sha256={f"src/track_b/{n}.py": sha256_file(Path(__file__).with_name(f"{n}.py")) for n in ("robust_loco", "robust_inputs", "robust_cont")},
        note="탐색적, prereg §20. 이미 본 2022 캡처 사용, 대시보드 교체에 쓰지 않음"), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.set_option("display.width", 220)
    print(pd.DataFrame(folds).to_string(index=False))
    print(res.groupby(["test", "model"])[["attack_n", "detected", "type_hit", "benign_n", "fp"]].mean().round(1).to_string())
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
