"""[탐색적, prereg §25] CESNET 서버 쪽 정상을 학습에 넣어 행동 입력이 2022로 옮겨지는지 본다. 2022는 학습에 쓰지 않는다.
학습 묶음 H(2021)·HC(2021+CESNET 학습 부분)·HCb(2021+CESNET 정상만), 입력 W·W2·S+W2·base, 고정 k=10, RF, 시드 0·1·2.

Run: uv run python -m src.track_b.behavior_cesnet --new-run-id 2026-11-14_v1 --sunday-run-id 2026-11-16_sunday --flows-run-id 2026-11-02_v1 --xml-flows-run-id 2026-10-31_v3 --probing-run-id 2026-11-08_v1 --run-id 2026-11-17_v1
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
from src.track_b.cesnet_pool import keep_row, parse_ppi, split_of, to_seq
from src.track_b.four_class import ATTACKS, COLS, XML, assign_parts

SEEDS, ATT_CAP, BEN_CAP = (0, 1, 2), 300, 2000
FP_LIMIT, DROP, DET_MIN, BIG = 0.0005, 0.01, 0.50, 2000
INPUTS = ("base", "W", "W2", "S+W2")
INPUTS_C = ("base", "C", "S+C")  # §26
INPUTS_C3 = ("base", "C3", "S+C3")  # §27
SEQ = [f"seq_{i}" for i in range(30)]
NEW_VICTIM = "https_0416_new_victim"


def cesnet_frame(path):
    c = pd.read_csv(path, usecols=["SRC_IP", "DST_IP", "TIME_FIRST", "SCENARIO", "CLASS", "PPI_PKT_DIRECTIONS", "PPI_PKT_LENGTHS"])
    dirs, lens = c.PPI_PKT_DIRECTIONS.map(parse_ppi), c.PPI_PKT_LENGTHS.map(parse_ppi)
    keep = np.array([keep_row(d, l) for d, l in zip(dirs, lens)])
    c, dirs, lens = c[keep].reset_index(drop=True), dirs[keep].reset_index(drop=True), lens[keep].reset_index(drop=True)
    seq = np.vstack([to_seq(d, l) for d, l in zip(dirs, lens)])
    df = pd.DataFrame(dict(pcap=c.SCENARIO, client_ip=c.SRC_IP, server_ip=c.DST_IP,
                           start_ts=pd.to_datetime(c.TIME_FIRST).astype("int64") / 1e9,
                           label=np.where(c.CLASS == 1, "bruteforce_https", "benign"), payload_packets=(seq != 0).sum(axis=1)))
    df = pd.concat([df, pd.DataFrame(seq, columns=SEQ)], axis=1)
    df = with_w(df)
    df["part"] = df.pcap.map(split_of)
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("new-run-id", "sunday-run-id", "flows-run-id", "xml-flows-run-id", "probing-run-id", "run-id"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--client", action="store_true", help="§26 클라이언트 단위 입력(C, S+C)으로 실행")
    parser.add_argument("--client3", action="store_true", help="§27 반복 신호만(C3, S+C3)으로 실행")
    args = parser.parse_args()
    from src.common.config import DATA_DIR

    root = Path(__file__).resolve().parents[2]
    inputs = INPUTS_C3 if args.client3 else INPUTS_C if args.client else INPUTS
    prefix = "track_b_behavior_client3" if args.client3 else "track_b_behavior_client" if args.client else "track_b_behavior_cesnet"
    out = root / "outputs/results" / f"{prefix}_{args.run_id}"
    if out.exists():
        raise FileExistsError("기존 결과를 덮어쓰지 않습니다")
    prereg = Path(r"C:\Users\kyle1\projects\2026-Capstone\docs\track_b_staged_prereg.md")
    p = lambda n, d: DATA_DIR / "processed" / f"{n}_{d}" / "flows.csv"
    load = lambda path: with_w(pd.read_csv(path, usecols=COLS, keep_default_na=False)).query("payload_packets > 0")
    https, xml, probing = load(p("track_b_https", args.flows_run_id)), load(p("track_b", args.xml_flows_run_id)), load(p("track_b_https_probing", args.probing_run_id))
    xml = xml.assign(label=xml.label.replace({"bruteforce_xml": XML}))
    data, _ = assign_parts(https, xml, probing)
    train21, sel = data[data.part == "train"].reset_index(drop=True), data[data.part == "test"].reset_index(drop=True)
    new = pd.concat([pd.read_csv(p("track_b_continuous_new", d), usecols=COLS, keep_default_na=False) for d in (args.new_run_id, args.sunday_run_id)], ignore_index=True)
    new = with_w(new[new.pcap.isin(CAPS22)]).query("payload_packets > 0").reset_index(drop=True)
    ces_path = DATA_DIR / "raw" / "cesnet_https_bruteforce" / "extracted" / "flows.csv"
    ces = cesnet_frame(ces_path)
    print("features ready", len(ces), flush=True)
    samp = lambda g: g.sample(n=min(len(g), ATT_CAP if (g.label != "benign").all() else BEN_CAP), random_state=0)
    ces_tr = pd.concat([samp(g) for _, g in ces[ces.part == "train"].groupby("pcap")], ignore_index=True)
    ces_te = pd.concat([samp(g) for _, g in ces[ces.part == "test"].groupby("pcap")], ignore_index=True)

    evals = {"v2_safe": sel[sel.source != NEW_VICTIM], "cesnet_test": ces_te}
    for pcap, short in CAPS22.items():
        evals[short] = new[new.pcap == pcap]
    sets = {"H": train21, "HC": pd.concat([train21, ces_tr], ignore_index=True), "HCb": pd.concat([train21, ces_tr[ces_tr.label == "benign"]], ignore_index=True)}
    rows = []
    for inp in inputs:
        xte = {k: feats(v, inp) for k, v in evals.items()}
        for tag, tr in sets.items():
            xtr, ytr = feats(tr, inp), tr.label.to_numpy()
            for seed in SEEDS:
                clf = make_model("rf", seed=seed, workers=2).fit(xtr, ytr)
                for name, df in evals.items():
                    pred, actual = clf.predict(xte[name]), df.label.to_numpy()
                    ben, att = actual == "benign", actual != "benign"
                    rows.append(dict(train=tag, input=inp, seed=seed, slice=name, attack_n=int(att.sum()), detected=int((pred[att] != "benign").sum()),
                                     benign_n=int(ben.sum()), fp=int((pred[ben] != "benign").sum()),
                                     **{f"det_{c}": int((pred[actual == c] != "benign").sum()) for c in ATTACKS}, **{f"n_{c}": int((actual == c).sum()) for c in ATTACKS}))
            print("done", inp, tag, flush=True)
    res = pd.DataFrame(rows)
    out.mkdir(parents=True)
    res.to_csv(out / "behavior_cesnet.csv", index=False)

    def get(tag, inp, seed, slc):
        return res[(res.train == tag) & (res.input == inp) & (res.seed == seed) & (res.slice == slc)].iloc[0]

    crit = {}
    for tag in sets:
        for inp in inputs:
            ok = True
            for seed in SEEDS:
                for c in CAPS22.values():
                    r = get(tag, inp, seed, c)
                    ok = ok and r.detected / r.attack_n >= DET_MIN and (r.benign_n < BIG or r.fp / r.benign_n <= FP_LIMIT)
                b, m = get("H", "base", seed, "v2_safe"), get(tag, inp, seed, "v2_safe")
                ok = ok and m.fp / m.benign_n <= FP_LIMIT and all(b[f"det_{c}"] / b[f"n_{c}"] - m[f"det_{c}"] / m[f"n_{c}"] <= DROP for c in ATTACKS)
            crit[f"{tag}|{inp}"] = bool(ok)
    (out / "criteria.json").write_text(json.dumps(crit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "metadata.json").write_text(json.dumps(dict(
        run_id=args.run_id, created=datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"), seeds=list(SEEDS), caps=dict(attack=ATT_CAP, benign=BEN_CAP),
        cesnet_rows_after_keep=len(ces), cesnet_train=len(ces_tr), cesnet_test=len(ces_te), prereg_sha256=sha256_file(prereg), cesnet_sha256=sha256_file(ces_path),
        code_sha256={f"src/track_b/{n}.py": sha256_file(Path(__file__).with_name(f"{n}.py")) for n in ("behavior_cesnet", "behavior_eval", "behavior", "cesnet_pool")},
        note="탐색적, prereg §25. 2022는 학습 미사용, 이미 본 자료"), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    s = res.groupby(["input", "train", "slice"])[["attack_n", "detected", "benign_n", "fp"]].mean().round(1)
    print(s.to_string())
    print(json.dumps(crit, ensure_ascii=False))
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
