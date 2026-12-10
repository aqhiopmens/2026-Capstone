"""[탐색적] τ별 곡선: 선택 자료와 새 pcap 4개에서 τ(공통)와 정상 확정 문턱(τ_정상만)을 바꿔 가며 오탐·탐지·보류·"정상으로 확정된 공격"을 센다.
새 pcap을 본 뒤 만드는 곡선이므로 여기서 고른 값은 사전 고정 평가가 아니다(prereg §11). 본 평가 결과(§10)는 바꾸지 않는다.

Run: uv run python -m src.track_b.continuous_curve --sel-run-id 2026-11-14_v1 --new-run-id 2026-11-14_v1 --flows-run-id 2026-11-02_v1 --xml-flows-run-id 2026-10-31_v3 --probing-run-id 2026-11-08_v1 --run-id <ID>
"""

import argparse
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd

from src.track_b.continuous_eval import K, SEEDS, load_train
from src.track_b.continuous_select import load as load_selection
from src.track_b.four_class import features
from src.track_b.staged import LABELS, decide_continuous, fit_proba

PREFIX = "track_b_continuous_"
TAUS = np.arange(50, 101) / 100
TAU_MAIN, K_START = 0.86, 4
SHORT = {"Monday_2022-04-11_0622_BRUTEFORCE_XML_150s.pcap": "XML0411", "Tuesday_2022-04-12_1418_BRUTEFORCE_XML_169s.pcap": "XML0412",
         "Tuesday_2022-04-12_0554_BRUTEFORCE_HTTPS_169s.pcap": "HTTPS0412", "Sunday_2021-05-02_1659.pcap": "SCAN1659"}


def count(dec, actual, mask):
    s, p = dec.status.to_numpy(dtype=object)[mask], dec.predicted.to_numpy(dtype=object)[mask]
    a = actual[mask]
    ben, atk = a == "benign", a != "benign"
    alarm = (s == "decided") & (p != "") & (p != "benign")
    conf_normal = (s == "decided") & (p == "benign")
    hold = s == "hold_confidence"
    return dict(benign_n=int(ben.sum()), fp=int((ben & alarm).sum()), attack_n=int(atk.sum()), detected=int((atk & alarm).sum()), type_hit=int((atk & (p == a)).sum()),
                decided=int((s == "decided").sum()), hold_input=int((s == "hold_input").sum()), hold_conf_benign=int((ben & hold).sum()),
                hold_conf_attack=int((atk & hold).sum()), attack_confirmed_normal=int((atk & conf_normal).sum()), benign_confirmed=int((ben & conf_normal).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sel-run-id", "new-run-id", "flows-run-id", "xml-flows-run-id", "probing-run-id", "run-id"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    from src.common.config import DATA_DIR

    root = Path(__file__).resolve().parents[2]
    out = root / "outputs/results" / f"{PREFIX}curve_{args.run_id}"
    if out.exists():
        raise FileExistsError("기존 곡선 결과를 덮어쓰지 않습니다")
    pred_dir = DATA_DIR / "predictions" / f"{PREFIX}curve_{args.run_id}"
    pred_dir.mkdir(parents=True, exist_ok=False)

    sel_proba, sel_rows, _ = load_selection(Namespace(run_id=args.sel_run_id, flows_run_id=args.flows_run_id, xml_flows_run_id=args.xml_flows_run_id,
                                                      probing_run_id=args.probing_run_id))
    train, _ = load_train(args, DATA_DIR)
    new = pd.read_csv(DATA_DIR / "processed" / f"track_b_continuous_new_{args.new_run_id}" / "flows.csv", keep_default_na=False)
    new = new[new.payload_packets > 0].reset_index(drop=True)
    new["end_s"] = pd.to_numeric(new.end_s, errors="coerce")
    scopes = {"selection": dict(proba=sel_proba, rows=sel_rows)}
    new_pcap = new.pcap.to_numpy()
    rows_all = []
    for si, seed in enumerate(SEEDS):
        proba_new = np.zeros((len(new), K, len(LABELS)), dtype=np.float32)
        for k in range(1, K + 1):
            proba_new[:, k - 1, :] = fit_proba(seed, features(train, k, "seq"), train.label.to_numpy(), features(new, k, "seq"))
            print("fit", seed, k, flush=True)
        np.save(pred_dir / f"new_proba_seed{seed}.npy", proba_new)
        inputs = {"selection": (sel_proba[si], sel_rows.payload_packets.to_numpy(), sel_rows.end_s.notna().to_numpy(),
                                sel_rows.midstream.to_numpy().astype(bool), sel_rows.label.to_numpy()),
                  "new": (proba_new.astype(float), new.payload_packets.to_numpy(), new.end_s.notna().to_numpy(), new.midstream.to_numpy().astype(bool), new.label.to_numpy())}
        for mode, grid in (("common", [(float(t), float(t)) for t in TAUS]), ("benign_only", [(TAU_MAIN, float(t)) for t in TAUS])):
            for tau_a, tau_b in grid:
                for part, (pr, payload, ended, mid, actual) in inputs.items():
                    dec = decide_continuous(pr, payload, ended, mid, tau=tau_a, k_start=K_START, tau_benign=tau_b)
                    scope_masks = {"selection": np.ones(len(actual), bool)} if part == "selection" else {SHORT[c]: new_pcap == c for c in SHORT}
                    for scope, mask in scope_masks.items():
                        rows_all.append(dict(scope=scope, seed=seed, mode=mode, tau_attack=round(tau_a, 2), tau_benign=round(tau_b, 2), **count(dec, actual, mask)))
            print("done", seed, mode, flush=True)
        del proba_new
    out.mkdir(parents=True)
    curve = pd.DataFrame(rows_all)
    curve.to_csv(out / "curve.csv", index=False)

    # 제안 규칙(곡선을 보기 전에 정함): 공통 τ 중 모든 범위·시드에서 정상 오탐 fp=0인 가장 작은 값
    common = curve[curve["mode"] == "common"]
    ok = common.groupby("tau_attack").fp.max()
    ok = ok[ok == 0]
    tau_suggest = float(ok.index.min()) if len(ok) else None
    suggest = dict(rule="공통 τ 중 선택 자료·새 pcap 4개·세 시드 모두에서 정상 오탐 0건인 가장 작은 τ", tau=tau_suggest, exploratory=True,
                   at_tau=curve[(curve["mode"] == "common") & (curve.tau_attack == tau_suggest) & (curve.seed == 0)].drop(columns=["mode", "seed"]).to_dict("records") if tau_suggest else None)
    (out / "suggest.json").write_text(json.dumps(suggest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    print("suggest τ", tau_suggest)
    print(curve[(curve["mode"] == "common") & (curve.seed == 0) & curve.tau_attack.isin([0.5, 0.7, 0.8, 0.86, 0.9, 1.0])][
        ["scope", "tau_attack", "fp", "benign_n", "detected", "attack_n", "decided", "hold_conf_benign", "hold_conf_attack", "attack_confirmed_normal"]].to_string(index=False))
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
