"""[prereg §18 2단계, §19 후보] 연속 판정 전체 정책 확인: 후보 입력으로 k=1..20 RF(시드 0·1·2)를 학습하고 세 τ를 선택 자료에서 다시 고른 뒤,
v2 정책(base 입력, τ 0.86/0.45/0.72, k_start=4)과 같은 행에서 비교한다. 2022 캡처는 쓰지 않는다.
선택 행: v2 시험(새 피해자는 따로), SCANCMS 05-02_1659, v2 시험(새 피해자 제외)의 MSS 1,380·1,400 재분할 복사본.
재분할 복사본의 payload 수 = 원래 수 + 앞 30개 안에서 늘어난 조각 수(근사), 종료 근거·midstream은 원래 연결 그대로.

Run: uv run python -m src.track_b.robust_cont --candidate AUG --aug-mss 1320,1360,1420 --new-run-id 2026-11-14_v1 --cont-run-id 2026-11-14_v1 --flows-run-id 2026-11-02_v1 --xml-flows-run-id 2026-10-31_v3 --probing-run-id 2026-11-08_v1 --run-id 2026-11-16_v1
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.common.results import sha256_file
from src.track_b.four_class import ATTACKS, COLS, XML, assign_parts
from src.track_b.robust_inputs import augment, make_input
from src.track_b.staged import ATTACK, NORMAL, SUSPECT, decide, decide_continuous, decide_tiers, fit_proba, policy_metrics, select_tau
from src.track_b.variants import resegment

SEEDS, STAGES, STRESS = (0, 1, 2), tuple(range(1, 21)), (1380, 1400)
V2 = dict(attack=0.86, suspect=0.45, benign=0.72, k_start=4)
TAUS = np.arange(50, 101) / 100
SUSPECT_GRID = (0.40, 0.45, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85)
FP_LIMIT, DROP, GAIN_MEAN, GAIN_SEED, SILENT, SUS_FP, SPREAD = 0.0005, 0.01, 0.20, 0.10, 0.005, 0.001, 0.01
SEQ = [f"seq_{i}" for i in range(30)]
SCANCMS, NEW_VICTIM = "Sunday_2021-05-02_1659.pcap", "https_0416_new_victim"


def selection_rows(args, DATA_DIR):
    paths = dict(https=DATA_DIR / "processed" / f"track_b_https_{args.flows_run_id}" / "flows.csv",
                 xml=DATA_DIR / "processed" / f"track_b_{args.xml_flows_run_id}" / "flows.csv",
                 probing=DATA_DIR / "processed" / f"track_b_https_probing_{args.probing_run_id}" / "flows.csv")
    load = lambda p: pd.read_csv(p, usecols=COLS + ["midstream"], keep_default_na=False).query("payload_packets > 0")
    https, xml, probing = (load(paths[n]) for n in ("https", "xml", "probing"))
    xml = xml.assign(label=xml.label.replace({"bruteforce_xml": XML}))
    data, _ = assign_parts(https, xml, probing)
    train, test = data[data.part == "train"].reset_index(drop=True), data[data.part == "test"].reset_index(drop=True)
    end = pd.read_csv(DATA_DIR / "predictions" / f"track_b_continuous_{args.cont_run_id}" / "end_evidence.csv")
    test = test.merge(end, on=["pcap", "flow_id"], how="left", validate="one_to_one")
    assert len(test) == 52642, len(test)
    new = pd.read_csv(DATA_DIR / "processed" / f"track_b_continuous_new_{args.new_run_id}" / "flows.csv", keep_default_na=False)
    scan = new[(new.pcap == SCANCMS) & (new.payload_packets > 0)].reset_index(drop=True)   # 2022 행은 쓰지 않는다
    del new
    scan["end_s"] = pd.to_numeric(scan.end_s, errors="coerce")

    def frame(df, slc, source, raw=None):
        raw = df[SEQ].to_numpy().astype(int) if raw is None else raw
        return dict(raw=raw, meta=pd.DataFrame(dict(slice=slc, actual=df.label.to_numpy(), source=source, payload=df.payload_packets.to_numpy().astype(int),
                                                      ended=df.end_s.notna().to_numpy(), midstream=df.midstream.astype(int).astype(bool).to_numpy())))
    parts = [frame(test, np.where(test.source == NEW_VICTIM, "new_victim", "v2_safe"), test.source.to_numpy()),
             frame(scan, "scancms", "scancms")]
    safe = test[test.source != NEW_VICTIM]
    raw_safe = safe[SEQ].to_numpy().astype(int)
    for m in STRESS:
        rr = resegment(raw_safe, mss=m, n=30)
        f = frame(safe, f"stress_{m}", f"stress_{m}", rr)
        f["meta"]["payload"] = f["meta"].payload + (rr != 0).sum(axis=1) - (raw_safe != 0).sum(axis=1)
        parts.append(f)
    raw = np.vstack([p["raw"] for p in parts])
    meta = pd.concat([p["meta"] for p in parts], ignore_index=True)
    return train, raw, meta, paths


def probas(train, raw, candidate, aug_mss):
    raw_tr, y_tr = train[SEQ].to_numpy().astype(int), train.label.to_numpy()
    if candidate.startswith("AUG"):
        raw_tr, y_tr = augment(raw_tr, y_tr, aug_mss)
    out = np.zeros((len(SEEDS), len(raw), len(STAGES), 4))
    for si, seed in enumerate(SEEDS):
        for ki, k in enumerate(STAGES):
            out[si, :, ki, :] = fit_proba(seed, make_input(raw_tr, k, candidate), y_tr, make_input(raw, k, candidate))
            print("fit", candidate, seed, k, flush=True)
    return out


def tier_table(dec, meta, seed, policy):
    rows = []
    for (slc, actual), g in meta.assign(status=dec.status.to_numpy()).groupby(["slice", "actual"]):
        vc = g.status.value_counts()
        rows.append(dict(policy=policy, seed=seed, slice=slc, actual=actual, n=len(g), **{s: int(vc.get(s, 0)) for s in (ATTACK, SUSPECT, NORMAL, "hold")}))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate", "aug-mss", "new-run-id", "cont-run-id", "flows-run-id", "xml-flows-run-id", "probing-run-id", "run-id"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--reuse-run-id", default="", help="저장한 확률을 다시 쓸 이전 실행 ID(재학습 안 함)")
    parser.add_argument("--silent-rule", choices=("absolute", "relative"), default="absolute", help="τ_정상 규칙(§18 absolute, §19.1 relative)")
    args = parser.parse_args()
    from src.common.config import DATA_DIR

    root = Path(__file__).resolve().parents[2]
    out = root / "outputs/results" / f"track_b_robust_cont_{args.run_id}"
    data_out = DATA_DIR / "predictions" / f"track_b_robust_cont_{args.run_id}"
    if out.exists() or (data_out.exists() and not args.reuse_run_id):
        raise FileExistsError("기존 결과를 덮어쓰지 않습니다")
    aug_mss = tuple(int(v) for v in args.aug_mss.split(","))
    prereg = Path(r"C:\Users\kyle1\projects\2026-Capstone\docs\track_b_staged_prereg.md")
    if args.reuse_run_id:   # §19.1: 재학습 없이 저장한 확률로 다시 판정
        data_out = DATA_DIR / "predictions" / f"track_b_robust_cont_{args.reuse_run_id}"
        p_base, p_cand = np.load(data_out / "proba_base.npy"), np.load(data_out / "proba_cand.npy")
        meta = pd.read_csv(data_out / "selection_rows.csv", keep_default_na=False)
        paths = {}
    else:
        train, raw, meta, paths = selection_rows(args, DATA_DIR)
        p_base, p_cand = probas(train, raw, "base", ()), probas(train, raw, args.candidate, aug_mss)
        data_out.mkdir(parents=True)
        np.save(data_out / "proba_base.npy", p_base)
        np.save(data_out / "proba_cand.npy", p_cand)
        meta.to_csv(data_out / "selection_rows.csv", index=False)

    pay, end, mid, actual, source = meta.payload.to_numpy(), meta.ended.to_numpy(), meta.midstream.to_numpy(), meta.actual.to_numpy(), meta.source.to_numpy()
    slices = meta.slice.to_numpy()

    # τ_공격: §1 규칙(선택 행 전체, 기준선 = 후보 모델 고정 k=10)
    baseline = pd.DataFrame([dict(seed=s, **policy_metrics(decide(p_cand[si][:, [9], :], pay, end, mid, stages=(10,), tau=0.0), actual, source))
                             for si, s in enumerate(SEEDS)])
    tau_a, k_start, tables = None, None, {}
    for ks in (1, 4):
        metrics = pd.DataFrame([dict(seed=s, tau=round(float(t), 2), **policy_metrics(decide_continuous(p_cand[si], pay, end, mid, tau=float(t), k_start=ks), actual, source))
                                for si, s in enumerate(SEEDS) for t in TAUS])
        tau, tables[ks] = select_tau(metrics, baseline)
        if tau is not None:
            tau_a, k_start = tau, ks
            break
    result = dict(tau_attack=tau_a, k_start=k_start)
    # τ_정상: 모든 조각·시드에서 정상으로 확정된 공격 ≤ 공격의 0.5%인 가장 작은 값
    tau_b = None
    silent_of = lambda d: (actual != "benign") & (d.predicted.to_numpy() == "benign")
    v2_silent = [silent_of(decide_continuous(p_base[si], pay, end, mid, tau=V2["attack"], k_start=V2["k_start"], tau_benign=V2["benign"]))
                 for si in range(len(SEEDS))]
    if tau_a is not None:
        for t in TAUS:
            ok = True
            for si in range(len(SEEDS)):
                silent = silent_of(decide_continuous(p_cand[si], pay, end, mid, tau=tau_a, k_start=k_start, tau_benign=float(t)))
                for slc in np.unique(slices):
                    m = (slices == slc) & (actual != "benign")
                    if args.silent_rule == "relative":   # §19.1: v2 정책보다 늘지 않음
                        ok = ok and silent[m].sum() <= v2_silent[si][m].sum()
                    else:
                        ok = ok and silent[m].sum() <= SILENT * m.sum()
            if ok:
                tau_b = round(float(t), 2)
                break
    result["tau_benign"] = tau_b
    # τ_의심: 정상 1,000건 이상 조각에서 정상 중 의심 ≤0.1%, 시드 간 (공격+의심) 포착 차 ≤ 공격의 1%, 가장 작은 값
    tau_s = None
    if tau_b is not None:
        for t in [v for v in SUSPECT_GRID if v < tau_a]:
            decs = [decide_tiers(p_cand[si], pay, end, mid, tau_a, t, tau_b, k_start).status.to_numpy() for si in range(len(SEEDS))]
            ok = True
            for slc in np.unique(slices):
                ben, att = (slices == slc) & (actual == "benign"), (slices == slc) & (actual != "benign")
                if ben.sum() >= 1000:
                    ok = ok and all((st[ben] == SUSPECT).mean() <= SUS_FP for st in decs)
                caught = [int(np.isin(st[att], [ATTACK, SUSPECT]).sum()) for st in decs]
                ok = ok and (max(caught) - min(caught)) <= SPREAD * att.sum()
            if ok:
                tau_s = t
                break
        result["suspect_disabled"] = tau_s is None
        tau_s = tau_a if tau_s is None else tau_s
    result["tau_suspect"] = tau_s

    rows, crit = [], dict(selected=result)
    if tau_b is None:
        crit["passed"] = False
        crit["reason"] = "τ_공격 또는 τ_정상 없음"
    else:
        per_seed = []
        for si, seed in enumerate(SEEDS):
            dv = decide_tiers(p_base[si], pay, end, mid, V2["attack"], V2["suspect"], V2["benign"], V2["k_start"])
            dn = decide_tiers(p_cand[si], pay, end, mid, tau_a, tau_s, tau_b, k_start)
            rows += tier_table(dv, meta, seed, "v2") + tier_table(dn, meta, seed, "new")
            sv, sn = dv.status.to_numpy(), dn.status.to_numpy()
            one = np.isin(slices, ["v2_safe", "scancms"])
            det = lambda st, m: float((st[m] == ATTACK).mean())
            drops = {c: det(sv, one & (actual == c)) - det(sn, one & (actual == c)) for c in ATTACKS}
            ben1 = one & (actual == "benign")
            fp1 = float((sn[ben1] == ATTACK).mean())
            sus1 = float((sn[ben1] == SUSPECT).mean())
            k10 = decide(p_cand[si][:, [9], :], pay, end, mid, stages=(10,), tau=0.0).status.to_numpy()
            decided_ratio = float(np.isin(sn[one], [ATTACK, NORMAL]).sum() / (k10[one] == "decided").sum())
            gain3 = float(np.mean([det(sn, (slices == f"stress_{m}") & (actual == c)) - det(sv, (slices == f"stress_{m}") & (actual == c)) for m in STRESS for c in ATTACKS]))
            fp3 = {m: float((sn[(slices == f"stress_{m}") & (actual == "benign")] == ATTACK).mean()) for m in STRESS}
            nv = (slices == "new_victim") & (actual != "benign")
            gain2 = det(sn, nv) - det(sv, nv)
            ok = all(d <= DROP for d in drops.values()) and fp1 <= FP_LIMIT and sus1 <= SUS_FP and decided_ratio >= 0.9 and all(v <= FP_LIMIT for v in fp3.values())
            per_seed.append(dict(seed=seed, drops=drops, fp_safe=fp1, fp_safe_n=int(ben1.sum()), suspect_safe=sus1, decided_ratio=decided_ratio,
                                 fp_stress=fp3, gain_stress=gain3, gain_new_victim=gain2, safe=ok))
        g3 = [p["gain_stress"] for p in per_seed]
        crit.update(per_seed=per_seed, gain_stress_mean=float(np.mean(g3)),
                    passed=bool(all(p["safe"] for p in per_seed) and np.mean(g3) >= GAIN_MEAN and min(g3) >= GAIN_SEED))
    out.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(out / "tiers_by_slice.csv", index=False)
    for ks, t in tables.items():
        t.to_csv(out / f"tau_conditions_k{ks}.csv", index=False)
    (out / "criteria.json").write_text(json.dumps(crit, ensure_ascii=False, indent=2, default=float) + "\n", encoding="utf-8")
    (out / "metadata.json").write_text(json.dumps(dict(
        run_id=args.run_id, reuse_run_id=args.reuse_run_id, silent_rule=args.silent_rule, candidate=args.candidate, aug_mss=list(aug_mss), created=datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"),
        v2_policy=V2, seeds=list(SEEDS), prereg_sha256=sha256_file(prereg), inputs={n: sha256_file(p) for n, p in paths.items()},
        proba_sha256=dict(base=sha256_file(data_out / "proba_base.npy"), cand=sha256_file(data_out / "proba_cand.npy")),
        rows=meta.slice.value_counts().to_dict(),
        code_sha256={f"src/track_b/{n}.py": sha256_file(Path(__file__).with_name(f"{n}.py")) for n in ("robust_cont", "robust_inputs", "staged", "variants")},
        note="prereg §18 2단계(§19 후보). 2022 미사용. 재분할 복사본 payload 수는 근사"), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    print(json.dumps({k: v for k, v in crit.items() if k != "per_seed"}, ensure_ascii=False, default=float))
    for p in crit.get("per_seed", []):
        print(p)
    t = pd.DataFrame(rows)
    if len(t):
        print(t[t.seed == 0].to_string(index=False))
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
