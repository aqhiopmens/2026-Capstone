"""[탐색적, prereg §15] CESNET 추가 학습 1단계: H-원본 / H-burst / HC-burst / HCa-burst를 고정 k=5·10·20, 시드 0·1·2, argmax로 비교한다.
범위: 선택 자료(새 피해자 분리), 새 pcap 4개(SCANCMS, 2022 XML 04-11·04-12, HTTPS 04-12), CESNET 시험(백본 정상 4,000, 시험 앱 공격 916).
판정(S1·S2·R·D·CESNET 안 확인)은 prereg §15의 사전 기준을 그대로 계산한다. §10을 바꾸지 않는 탐색 결과다.

Run: uv run python -m src.track_b.cesnet_run --cesnet-run-id 2026-11-15_v1 --new-run-id 2026-11-14_v1 --flows-run-id 2026-11-02_v1 --xml-flows-run-id 2026-10-31_v3 --probing-run-id 2026-11-08_v1 --run-id <ID>
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.results import sha256_file
from src.track_b.cesnet_pool import burst
from src.track_b.continuous_curve import SHORT
from src.track_b.four_class import COLS, XML, assign_parts
from src.track_b.staged import LABELS, fit_proba
from src.track_b.variants import transform

SEEDS, KS = (0, 1, 2), (5, 10, 20)
SEQ = [f"seq_{i}" for i in range(30)]
GROUPS = ("H-orig", "H-burst", "HC-burst", "HCa-burst")
FP_LIMIT = 0.0005  # S1: 정상 오탐률 ≤ 0.05%
LABEL_ARR = np.array(LABELS, dtype=object)


def count(pred, actual, mask):
    p, a = pred[mask], actual[mask]
    ben, atk = a == "benign", a != "benign"
    alarm = p != "benign"
    return dict(benign_n=int(ben.sum()), fp=int((ben & alarm).sum()), attack_n=int(atk.sum()), detected=int((atk & alarm).sum()), type_hit=int((atk & (p == a)).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cesnet-run-id", "new-run-id", "flows-run-id", "xml-flows-run-id", "probing-run-id", "run-id"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    from src.common.config import DATA_DIR

    root = Path(__file__).resolve().parents[2]
    out = root / "outputs/results" / f"track_b_cesnet_pool_{args.run_id}"
    if out.exists():
        raise FileExistsError("기존 결과를 덮어쓰지 않습니다")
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
    ces = pd.read_csv(DATA_DIR / "processed" / f"track_b_cesnet_pool_{args.cesnet_run_id}" / "rows.csv")
    ces_tr, ces_te = ces[ces.part == "train"].reset_index(drop=True), ces[ces.part == "test"].reset_index(drop=True)

    raw = dict(h_train=train[SEQ].to_numpy().astype(int), sel=sel[SEQ].to_numpy().astype(int), new=new[SEQ].to_numpy().astype(int),
               c_train=ces_tr[SEQ].to_numpy().astype(int), c_test=ces_te[SEQ].to_numpy().astype(int))
    y = dict(h_train=train.label.to_numpy(), c_train=ces_tr.label.to_numpy())
    sel_actual, new_actual, c_actual = sel.label.to_numpy(), new.label.to_numpy(), ces_te.label.to_numpy()
    new_pcap = new.pcap.to_numpy()
    scopes = {"sel_all": ("sel", np.ones(len(sel), bool)),
              "sel_new_victim": ("sel", (sel.source == "https_0416_new_victim").to_numpy()),
              "sel_without_new_victim": ("sel", (sel.source != "https_0416_new_victim").to_numpy()),
              "cesnet_test_backbone": ("cesnet", (c_actual == "benign")),
              "cesnet_test_apps": ("cesnet", (c_actual != "benign"))}
    for cap, short in SHORT.items():
        scopes[short] = ("new", new_pcap == cap)
    actual_of = dict(sel=sel_actual, new=new_actual, cesnet=c_actual)

    rows, overlap = [], []
    for k in KS:
        feats = {}
        for name in ("h_train", "sel", "new", "c_train", "c_test"):
            feats[("orig", name)] = transform(raw[name], k, "base")
            feats[("burst", name)] = burst(raw[name], k)
        # CESNET 시험 행과 학습 행의 burst 벡터가 같은 비율(보고용)
        trset = set(map(tuple, feats[("burst", "c_train")]))
        same = np.array([tuple(r) in trset for r in feats[("burst", "c_test")]])
        overlap.append(dict(k=k, test_rows=len(same), same_as_train=int(same.sum()), rate=float(same.mean())))
        for group in GROUPS:
            rep = "orig" if group == "H-orig" else "burst"
            xtr, ytr = feats[(rep, "h_train")], y["h_train"]
            if group in ("HC-burst", "HCa-burst"):
                xc, yc = feats[(rep, "c_train")], y["c_train"]
                if group == "HCa-burst":
                    keep = yc != "benign"
                    xc, yc = xc[keep], yc[keep]
                xtr, ytr = np.vstack([xtr, xc]), np.concatenate([ytr, yc])
            xall = np.vstack([feats[(rep, "sel")], feats[(rep, "new")], feats[(rep, "c_test")]])
            sel_n, new_n = len(sel), len(new)
            for seed in SEEDS:
                pred = LABEL_ARR[fit_proba(seed, xtr, ytr, xall).argmax(axis=1)]
                parts = dict(sel=pred[:sel_n], new=pred[sel_n:sel_n + new_n], cesnet=pred[sel_n + new_n:])
                for scope, (src, mask) in scopes.items():
                    rows.append(dict(group=group, k=k, seed=seed, scope=scope, **count(parts[src], actual_of[src], mask)))
            print("done", group, k, flush=True)

    out.mkdir(parents=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "cesnet_pool.csv", index=False)
    pd.DataFrame(overlap).to_csv(out / "cesnet_test_overlap.csv", index=False)
    res["det_rate"] = res.detected / res.attack_n.where(res.attack_n > 0)
    res["fp_rate"] = res.fp / res.benign_n.where(res.benign_n > 0)
    mean = res.groupby(["group", "k", "scope"]).agg(det_rate=("det_rate", "mean"), fp_rate=("fp_rate", "mean"), fp_rate_max=("fp_rate", "max"), benign_n=("benign_n", "first"), attack_n=("attack_n", "first")).reset_index()
    mean.to_csv(out / "cesnet_pool_mean.csv", index=False)

    # prereg §15 사전 기준 (k별)
    big = ["sel_all", "SCAN1659", "XML0412", "HTTPS0412", "cesnet_test_backbone"]
    targets = ["XML0411", "XML0412", "HTTPS0412", "sel_new_victim"]
    same_env = ["SCAN1659", "sel_without_new_victim"]
    verdicts = []
    for k in KS:
        m = mean[mean.k == k]
        r = res[res.k == k]

        def safe(g):
            s1 = all(r[(r.group == g) & (r.scope == s)].fp_rate.max() <= FP_LIMIT for s in big)
            base = m[(m.group == "H-orig") & m.scope.isin(same_env)].set_index("scope").det_rate
            cur = m[(m.group == g) & m.scope.isin(same_env)].set_index("scope").det_rate
            s2 = bool(((base - cur) <= 0.01).all())
            return bool(s1), s2

        def gain(a, b):
            out_g = {}
            for t in targets:
                ga = r[(r.group == a) & (r.scope == t)].set_index("seed").det_rate
                gb = r[(r.group == b) & (r.scope == t)].set_index("seed").det_rate
                d = (ga - gb)
                out_g[t] = dict(mean=float(d.mean()), min_seed=float(d.min()))
            return out_g

        for name, a, b in (("R", "H-burst", "H-orig"), ("D", "HC-burst", "H-burst")):
            g = gain(a, b)
            s1, s2 = safe(a)
            passed = bool(s1 and s2 and any(v["mean"] >= 0.20 and v["min_seed"] >= 0.10 for v in g.values()))
            verdicts.append(dict(k=k, effect=name, s1=s1, s2=s2, gains=g, passed=passed))
        hc_apps = r[(r.group == "HC-burst") & (r.scope == "cesnet_test_apps")].det_rate.mean()
        hc_bb = r[(r.group == "HC-burst") & (r.scope == "cesnet_test_backbone")].fp_rate.max()
        verdicts.append(dict(k=k, effect="CESNET-in", apps_detection=float(hc_apps), backbone_fp_max=float(hc_bb), passed=bool(hc_apps >= 0.90 and hc_bb <= FP_LIMIT)))
    (out / "criteria.json").write_text(json.dumps(verdicts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "metadata.json").write_text(json.dumps(dict(
        run_id=args.run_id, groups=list(GROUPS), ks=list(KS), seeds=list(SEEDS), fp_limit=FP_LIMIT, inputs={n: sha256_file(p) for n, p in paths.items()},
        cesnet_rows_sha256=sha256_file(DATA_DIR / "processed" / f"track_b_cesnet_pool_{args.cesnet_run_id}" / "rows.csv"),
        new_flows_sha256=sha256_file(DATA_DIR / "processed" / f"track_b_continuous_new_{args.new_run_id}" / "flows.csv"),
        code_sha256={f"src/track_b/{n}.py": sha256_file(Path(__file__).with_name(f"{n}.py")) for n in ("cesnet_run", "cesnet_pool", "variants")},
        note="탐색적, prereg §15. 2022는 이미 본 자료, §10 판정 불변"), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    for k in (10,):
        print(f"k={k} 탐지율")
        print(mean[mean.k == k].pivot(index="scope", columns="group", values="det_rate").round(3)[list(GROUPS)].to_string())
        print(f"k={k} 정상 오탐률(최대)")
        print(mean[mean.k == k].pivot(index="scope", columns="group", values="fp_rate_max").round(5)[list(GROUPS)].to_string())
    print(json.dumps([{k_: v for k_, v in v_.items() if k_ != "gains"} for v_ in verdicts], ensure_ascii=False))
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
