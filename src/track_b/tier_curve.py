"""[탐색적] 4단계(공격/의심/정상/보류) τ_의심 곡선. 저장해 둔 확률(선택 자료 proba.npy, 새 pcap new_proba_seed*.npy)로 재학습 없이 계산한다.
새 pcap을 본 뒤 만드는 곡선이므로 여기서 정한 값은 사전 고정 평가가 아니다(prereg §12).

Run: uv run python -m src.track_b.tier_curve --sel-run-id 2026-11-14_v1 --new-run-id 2026-11-14_v1 --curve-run-id 2026-11-14_v1 --flows-run-id 2026-11-02_v1 --xml-flows-run-id 2026-10-31_v3 --probing-run-id 2026-11-08_v1 --run-id <ID>
"""

import argparse
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd

from src.track_b.continuous_curve import SHORT
from src.track_b.continuous_eval import SEEDS
from src.track_b.continuous_select import load as load_selection
from src.track_b.staged import decide_tiers

PREFIX = "track_b_continuous_"
TAU_ATTACK, K_START = 0.86, 4
GRID = [(round(t, 2), 0.72) for t in np.arange(0.40, 0.861, 0.01)] + [(t, 0.86) for t in (0.5, 0.6, 0.7)]  # (τ_의심, τ_정상)


def count(dec, actual, mask):
    s, r, p = (dec[c].to_numpy(dtype=object)[mask] for c in ("status", "reason", "predicted"))
    a = actual[mask]
    ben, atk = a == "benign", a != "benign"
    row = dict(benign_n=int(ben.sum()), attack_n=int(atk.sum()))
    for who, m in (("benign", ben), ("attack", atk)):
        row[f"{who}_as_attack"] = int((m & (s == "attack")).sum())
        row[f"{who}_as_suspect"] = int((m & (s == "suspect")).sum())
        row[f"{who}_as_normal"] = int((m & (s == "normal")).sum())
        row[f"{who}_hold_conf"] = int((m & (s == "hold") & (r == "confidence")).sum())
        row[f"{who}_hold_input"] = int((m & (s == "hold") & (r == "input")).sum())
    row["type_hit_attack"] = int((atk & (s == "attack") & (p == a)).sum())
    row["type_hit_suspect"] = int((atk & (s == "suspect") & (p == a)).sum())
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sel-run-id", "new-run-id", "curve-run-id", "flows-run-id", "xml-flows-run-id", "probing-run-id", "run-id"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    from src.common.config import DATA_DIR

    root = Path(__file__).resolve().parents[2]
    out = root / "outputs/results" / f"{PREFIX}tiers_{args.run_id}"
    if out.exists():
        raise FileExistsError("기존 4단계 곡선 결과를 덮어쓰지 않습니다")
    sel_proba, sel_rows, _ = load_selection(Namespace(run_id=args.sel_run_id, flows_run_id=args.flows_run_id, xml_flows_run_id=args.xml_flows_run_id,
                                                      probing_run_id=args.probing_run_id))
    new = pd.read_csv(DATA_DIR / "processed" / f"track_b_continuous_new_{args.new_run_id}" / "flows.csv", keep_default_na=False)
    new = new[new.payload_packets > 0].reset_index(drop=True)
    new["end_s"] = pd.to_numeric(new.end_s, errors="coerce")
    new_pcap = new.pcap.to_numpy()
    pdir = DATA_DIR / "predictions" / f"{PREFIX}curve_{args.curve_run_id}"
    rows_all = []
    for si, seed in enumerate(SEEDS):
        proba_new = np.load(pdir / f"new_proba_seed{seed}.npy").astype(float)
        parts = {"selection": (sel_proba[si], sel_rows.payload_packets.to_numpy(), sel_rows.end_s.notna().to_numpy(),
                               sel_rows.midstream.to_numpy().astype(bool), sel_rows.label.to_numpy()),
                 "new": (proba_new, new.payload_packets.to_numpy(), new.end_s.notna().to_numpy(), new.midstream.to_numpy().astype(bool), new.label.to_numpy())}
        for tau_s, tau_b in GRID:
            for part, (pr, payload, ended, mid, actual) in parts.items():
                dec = decide_tiers(pr, payload, ended, mid, tau_attack=TAU_ATTACK, tau_suspect=tau_s, tau_benign=tau_b, k_start=K_START)
                masks = {"selection": np.ones(len(actual), bool)} if part == "selection" else {SHORT[c]: new_pcap == c for c in SHORT}
                for scope, mask in masks.items():
                    rows_all.append(dict(scope=scope, seed=seed, tau_attack=TAU_ATTACK, tau_suspect=tau_s, tau_benign=tau_b, **count(dec, actual, mask)))
        print("done seed", seed, flush=True)
    out.mkdir(parents=True)
    curve = pd.DataFrame(rows_all)
    curve.to_csv(out / "tiers_curve.csv", index=False)

    # 선택 규칙(곡선을 보기 전에 정함, prereg §12): τ_정상=0.72 곡선에서 (a) 표본 1,000건 이상 정상 범위 모두·세 시드 모두에서 정상 중 의심 비율 <= 0.1%,
    # (b) 모든 범위에서 시드 간 (공격+의심으로 잡은 공격) 건수의 최대-최소 <= 공격 수의 1%를 만족하는 가장 작은 τ_의심
    c = curve[curve.tau_benign == 0.72].copy()
    c["susp_rate"] = c.benign_as_suspect / c.benign_n
    c["caught"] = c.attack_as_attack + c.attack_as_suspect
    ok = []
    for tau_s, g in c.groupby("tau_suspect"):
        big = g[g.benign_n >= 1000]
        a = (big.susp_rate <= 0.001).all()
        spread = g.groupby("scope").caught.agg(lambda v: v.max() - v.min())
        n_atk = g.groupby("scope").attack_n.first()
        b = (spread <= 0.01 * n_atk).all()
        ok.append(dict(tau_suspect=tau_s, cond_suspect_rate=bool(a), cond_seed_stable=bool(b), passed=bool(a and b)))
    ok = pd.DataFrame(ok)
    ok.to_csv(out / "tau_suspect_rule.csv", index=False)
    suggest = float(ok[ok.passed].tau_suspect.min()) if ok.passed.any() else None
    (out / "suggest.json").write_text(json.dumps(dict(rule="prereg §12", tau_attack=TAU_ATTACK, tau_benign=0.72, tau_suspect=suggest, exploratory=True), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    print("suggest τ_의심", suggest)
    show = c[(c.seed == 0) & c.tau_suspect.isin([0.45, 0.5, 0.6, 0.7, 0.8, 0.86])]
    print(show[["scope", "tau_suspect", "benign_n", "benign_as_suspect", "benign_hold_conf", "attack_n", "attack_as_attack", "attack_as_suspect", "attack_as_normal", "attack_hold_conf"]].to_string(index=False))
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
