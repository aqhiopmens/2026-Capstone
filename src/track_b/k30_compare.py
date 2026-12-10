"""[탐색적, prereg §23] 최대 관찰 패킷 수 K=20 대 K=30. v2 입력·학습 행·RF로 k=1..30 모델(시드 0·1·2)을 학습해
K=20 정책(v2 τ)과 K=30 정책(τ 재선택)을 같은 연결에서 비교한다. 2021 선택 자료로 τ를 고르고, 2022 캡처 4개는 보고만 한다(이미 본 자료).

Run: uv run python -m src.track_b.k30_compare --new-run-id 2026-11-14_v1 --sunday-run-id 2026-11-16_sunday --cont-run-id 2026-11-14_v1 --flows-run-id 2026-11-02_v1 --xml-flows-run-id 2026-10-31_v3 --probing-run-id 2026-11-08_v1 --run-id 2026-11-17_v1
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.common.results import sha256_file
from src.track_b.robust_cont import SEQ, selection_rows
from src.track_b.robust_inputs import make_input
from src.track_b.staged import (ATTACK, HOLD, NORMAL, SUSPECT, decide, decide_continuous, decide_tiers, fit_proba, policy_metrics,
                                select_tau)

SEEDS, K30 = (0, 1, 2), 30
V2 = dict(attack=0.86, suspect=0.45, benign=0.72, k_start=4)
TAUS = np.arange(50, 101) / 100
SUSPECT_GRID = (0.40, 0.45, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85)
CAPS22 = {"Monday_2022-04-11_0622_BRUTEFORCE_XML_150s.pcap": "XML0411", "Tuesday_2022-04-12_1418_BRUTEFORCE_XML_169s.pcap": "XML0412",
          "Tuesday_2022-04-12_0554_BRUTEFORCE_HTTPS_169s.pcap": "HTTPS0412", "Sunday_2022-04-10_2335_BRUTEFORCE_HTTPS_150s.pcap": "HTTPS0410"}


def table(dec, slices, actual, seed, policy):
    df = pd.DataFrame(dict(slice=slices, actual=actual, status=dec.status.to_numpy(), reason=dec.reason.to_numpy(), k=dec.stage_k.to_numpy()))
    rows = []
    for (s, a), g in df.groupby(["slice", "actual"]):
        vc = g.status.value_counts()
        rows.append(dict(policy=policy, seed=seed, slice=s, actual=a, n=len(g), **{x: int(vc.get(x, 0)) for x in (ATTACK, SUSPECT, NORMAL, HOLD)},
                         hold_confidence=int(((g.status == HOLD) & (g.reason == "confidence")).sum()), hold_input=int(((g.status == HOLD) & (g.reason == "input")).sum()),
                         normal_k_mean=float(g.k[g.status == NORMAL].mean()) if (g.status == NORMAL).any() else np.nan,
                         attack_k_median=float(g.k[g.status == ATTACK].median()) if (g.status == ATTACK).any() else np.nan))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("new-run-id", "sunday-run-id", "cont-run-id", "flows-run-id", "xml-flows-run-id", "probing-run-id", "run-id"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    from src.common.config import DATA_DIR

    root = Path(__file__).resolve().parents[2]
    out = root / "outputs/results" / f"track_b_k30_{args.run_id}"
    tmp = DATA_DIR / "predictions" / f"track_b_k30_{args.run_id}"
    if out.exists() or tmp.exists():
        raise FileExistsError("기존 결과를 덮어쓰지 않습니다")
    tmp.mkdir(parents=True)
    prereg = Path(r"C:\Users\kyle1\projects\2026-Capstone\docs\track_b_staged_prereg.md")
    train, raw, meta, _ = selection_rows(args, DATA_DIR)
    keep = ~meta.slice.str.startswith("stress").to_numpy()
    raw21, m21 = raw[keep], meta[keep].reset_index(drop=True)
    paths = [DATA_DIR / "processed" / f"track_b_continuous_new_{args.new_run_id}" / "flows.csv",
             DATA_DIR / "processed" / f"track_b_continuous_new_{args.sunday_run_id}" / "flows.csv"]
    f22 = pd.concat([pd.read_csv(p, keep_default_na=False) for p in paths], ignore_index=True)
    f22 = f22[f22.pcap.isin(CAPS22) & (f22.payload_packets > 0)].reset_index(drop=True)
    f22["end_s"] = pd.to_numeric(f22.end_s, errors="coerce")
    raw22 = f22[SEQ].to_numpy().astype(int)
    m22 = pd.DataFrame(dict(slice=f22.pcap.map(CAPS22).to_numpy(), actual=f22.label.to_numpy(), source="y2022", payload=f22.payload_packets.to_numpy(),
                            ended=f22.end_s.notna().to_numpy(), midstream=f22.midstream.astype(int).astype(bool).to_numpy()))

    raw_tr, y_tr = train[SEQ].to_numpy().astype(int), train.label.to_numpy()
    p21 = np.zeros((len(SEEDS), len(raw21), K30, 4))
    for si, seed in enumerate(SEEDS):
        p22 = np.zeros((len(raw22), K30, 4), dtype=np.float32)
        for k in range(1, K30 + 1):
            from src.common.models import make_model
            model = make_model("rf", seed=seed, workers=2).fit(make_input(raw_tr, k, "base"), y_tr)
            p21[si, :, k - 1, :] = model.predict_proba(make_input(raw21, k, "base"))
            p22[:, k - 1, :] = model.predict_proba(make_input(raw22, k, "base"))
            print("fit", seed, k, flush=True)
        np.save(tmp / f"p22_seed{seed}.npy", p22)
        del p22

    pay, end, mid, act, src, slc = (m21[c].to_numpy() for c in ("payload", "ended", "midstream", "actual", "source", "slice"))
    # τ_공격(§1 규칙, 기준선 = 고정 k=10)
    base = pd.DataFrame([dict(seed=s, **policy_metrics(decide(p21[si][:, [9], :], pay, end, mid, stages=(10,), tau=0.0), act, src)) for si, s in enumerate(SEEDS)])
    tau_a = ks = None
    for k_start in (1, 4):
        met = pd.DataFrame([dict(seed=s, tau=round(float(t), 2), **policy_metrics(decide_continuous(p21[si], pay, end, mid, tau=float(t), k_start=k_start), act, src))
                            for si, s in enumerate(SEEDS) for t in TAUS])
        t, _ = select_tau(met, base)
        if t is not None:
            tau_a, ks = t, k_start
            break
    # τ_정상(§19.1 상대 규칙: 조각·시드별 정상 확정 공격 수 ≤ K=20 정책)
    silent = lambda d: (act != "benign") & (d.predicted.to_numpy() == "benign")
    ref = [silent(decide_continuous(p21[si][:, :20], pay, end, mid, tau=V2["attack"], k_start=V2["k_start"], tau_benign=V2["benign"])) for si in range(len(SEEDS))]
    tau_b = None
    if tau_a is not None:
        for t in TAUS:
            if all(silent(decide_continuous(p21[si], pay, end, mid, tau=tau_a, k_start=ks, tau_benign=float(t)))[(slc == s) & (act != "benign")].sum()
                   <= ref[si][(slc == s) & (act != "benign")].sum() for si in range(len(SEEDS)) for s in np.unique(slc)):
                tau_b = round(float(t), 2)
                break
    # τ_의심(§12 조건)
    tau_s = tau_a
    if tau_b is not None:
        for t in [v for v in SUSPECT_GRID if v < tau_a]:
            st = [decide_tiers(p21[si], pay, end, mid, tau_a, t, tau_b, ks).status.to_numpy() for si in range(len(SEEDS))]
            ok = True
            for s in np.unique(slc):
                ben, att = (slc == s) & (act == "benign"), (slc == s) & (act != "benign")
                if ben.sum() >= 1000:
                    ok = ok and all((x[ben] == SUSPECT).mean() <= 0.001 for x in st)
                caught = [int(np.isin(x[att], [ATTACK, SUSPECT]).sum()) for x in st]
                ok = ok and max(caught) - min(caught) <= 0.01 * att.sum()
            if ok:
                tau_s = t
                break
    sel = dict(tau_attack=tau_a, k_start=ks, tau_benign=tau_b, tau_suspect=tau_s, suspect_disabled=tau_s == tau_a)
    print("selected", sel, flush=True)

    rows = []
    for si, seed in enumerate(SEEDS):
        p22 = np.load(tmp / f"p22_seed{seed}.npy")
        for p, m in ((p21[si], m21), (p22, m22)):
            pa, en, mi, ac, sl = (m[c].to_numpy() for c in ("payload", "ended", "midstream", "actual", "slice"))
            rows += table(decide_tiers(p[:, :20], pa, en, mi, V2["attack"], V2["suspect"], V2["benign"], V2["k_start"]), sl, ac, seed, "K20_v2")
            if tau_b is not None:
                rows += table(decide_tiers(p, pa, en, mi, tau_a, tau_s, tau_b, ks), sl, ac, seed, "K30")
    res = pd.DataFrame(rows)
    out.mkdir(parents=True)
    res.to_csv(out / "k30_compare.csv", index=False)
    (out / "selection.json").write_text(json.dumps(sel, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "metadata.json").write_text(json.dumps(dict(
        run_id=args.run_id, created=datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"), seeds=list(SEEDS), v2_policy=V2, selection=sel,
        prereg_sha256=sha256_file(prereg), code_sha256={f"src/track_b/{n}.py": sha256_file(Path(__file__).with_name(f"{n}.py")) for n in ("k30_compare", "staged", "robust_cont")},
        note="탐색적, prereg §23. 2022는 이미 본 자료, 보고만"), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    s = res.groupby(["slice", "actual", "policy"])[["n", ATTACK, SUSPECT, NORMAL, "hold_confidence", "hold_input", "normal_k_mean"]].mean().round(1)
    print(s.to_string())
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
