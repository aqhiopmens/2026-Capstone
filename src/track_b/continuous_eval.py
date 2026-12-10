"""새 HIKARI pcap 최종 평가(prereg §1): 선택 자료에서 고정한 τ·k_start로 고정 k=10 / 고정 k=10+보류 / 연속 판정(참고: 고정 k=20+보류)을
캡처별·시드별로 비교하고 "도움 됨 / 안 됨 / 판단 불가 / 차이 없음"을 판정한다. τ·단계는 여기서 바꾸지 않는다.

학습은 선택 자료 실행과 같은 입력·분할·RF 설정(시드 0,1,2 × k=1..20, v2와 같음)을 다시 학습한다(모델은 저장하지 않았다).
평가 대상 = payload_packets > 0 인 443 연결(선택 자료와 같은 분모 정의).
Run: uv run python -m src.track_b.continuous_eval --sel-run-id 2026-11-14_v1 --new-run-id 2026-11-14_v1 --flows-run-id 2026-11-02_v1 --xml-flows-run-id 2026-10-31_v3 --probing-run-id 2026-11-08_v1 --run-id <ID>
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.results import sha256_file
from src.track_b.four_class import COLS, XML, assign_parts, features
from src.track_b.staged import (LABELS, HELPED, decide, decide_continuous, decision_time, fit_proba, judge_capture, overall_judgment,
                                policy_metrics)

SEEDS, K = (0, 1, 2), 20
POINTS = (5, 10, 20)
SECONDS = (0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30)
PREFIX = "track_b_continuous_"


def load_train(args, DATA_DIR):
    paths = dict(https=DATA_DIR / "processed" / f"track_b_https_{args.flows_run_id}" / "flows.csv",
                 xml=DATA_DIR / "processed" / f"track_b_{args.xml_flows_run_id}" / "flows.csv",
                 probing=DATA_DIR / "processed" / f"track_b_https_probing_{args.probing_run_id}" / "flows.csv")
    load = lambda p: pd.read_csv(p, usecols=COLS, keep_default_na=False).query("payload_packets > 0")
    https, xml, probing = (load(paths[n]) for n in ("https", "xml", "probing"))
    xml = xml.assign(label=xml.label.replace({"bruteforce_xml": XML}))
    data, _ = assign_parts(https, xml, probing)
    return data[data.part == "train"].reset_index(drop=True), paths


def alarm(dec):
    return ((dec.status == "decided") & (dec.predicted != "") & (dec.predicted != "benign")).to_numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sel-run-id", "new-run-id", "flows-run-id", "xml-flows-run-id", "probing-run-id", "run-id"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    from src.common.config import DATA_DIR

    root = Path(__file__).resolve().parents[2]
    out = root / "outputs/results" / f"{PREFIX}eval_{args.run_id}"
    if out.exists():
        raise FileExistsError("기존 평가 결과를 덮어쓰지 않습니다")
    sel = json.loads((root / "outputs/results" / f"{PREFIX}{args.sel_run_id}" / "tau_selection.json").read_text(encoding="utf-8"))
    if sel["tau"] is None:
        raise SystemExit("선택 실패: 새 pcap 결과는 보조로만 보고하므로 이 스크립트로 판정하지 않는다(prereg)")
    tau, k_start = float(sel["tau"]), int(sel["k_start"])
    print("τ", tau, "k_start", k_start, flush=True)

    train, train_paths = load_train(args, DATA_DIR)
    new_path = DATA_DIR / "processed" / f"track_b_continuous_new_{args.new_run_id}" / "flows.csv"
    new = pd.read_csv(new_path, keep_default_na=False)
    new = new[new.payload_packets > 0].reset_index(drop=True)
    tcols = [f"t_{i}" for i in range(30)]
    for c in tcols + ["end_s"]:
        new[c] = pd.to_numeric(new[c], errors="coerce")
    ended, midstream = new.end_s.notna().to_numpy(), new.midstream.to_numpy().astype(bool)
    payload, actual, pcap = new.payload_packets.to_numpy(), new.label.to_numpy(), new.pcap.to_numpy()
    times, end_s = new[tcols].to_numpy(), new.end_s.to_numpy()
    captures = sorted(new.pcap.unique())
    print("평가 대상 연결", len(new), new.groupby(["pcap", "label"]).size().to_dict(), flush=True)

    metrics_rows, judge_rows, curve_rows, time_rows, trans_rows, firstk_rows, kept = [], [], [], [], [], [], []
    per_capture_seed = {c: [] for c in captures}
    for si, seed in enumerate(SEEDS):
        proba = np.zeros((len(new), K, len(LABELS)))
        for k in range(1, K + 1):
            proba[:, k - 1, :] = fit_proba(seed, features(train, k, "seq"), train.label.to_numpy(), features(new, k, "seq"))
            print("fit", seed, k, flush=True)
        pols = {
            "fixed_k10": decide(proba[:, [9], :], payload, ended, midstream, stages=(10,), tau=0.0),
            "fixed_k10_hold": decide(proba[:, [9], :], payload, ended, midstream, stages=(10,), tau=tau),
            "continuous": decide_continuous(proba, payload, ended, midstream, tau=tau, k_start=k_start),
            "fixed_k20_hold": decide(proba[:, [19], :], payload, ended, midstream, stages=(20,), tau=tau),
        }
        t = {n: decision_time(d, times, end_s) for n, d in pols.items()}
        a = {n: alarm(d) for n, d in pols.items()}
        for cap in captures:
            m = pcap == cap
            atk = m & (actual != "benign")
            ben = m & (actual == "benign")
            for n, d in pols.items():
                sub = d[m].reset_index(drop=True)
                metrics_rows.append(dict(pcap=cap, seed=seed, policy=n, tau=tau if n != "fixed_k10" else 0.0, **policy_metrics(sub, actual[m], pcap[m])))
            common = atk & a["continuous"] & a["fixed_k10"]
            diff = t["continuous"][common] - t["fixed_k10"][common]
            time_rows.append(dict(pcap=cap, seed=seed, common=int(common.sum()), median_diff=float(np.median(diff)) if len(diff) else np.nan,
                                  p25=float(np.quantile(diff, .25)) if len(diff) else np.nan, p75=float(np.quantile(diff, .75)) if len(diff) else np.nan,
                                  earlier=int((diff < 0).sum()), same=int((diff == 0).sum()), later=int((diff > 0).sum())))
            for n in pols:
                st = pols[n].stage_k.to_numpy()
                for p in POINTS:
                    curve_rows.append(dict(pcap=cap, seed=seed, policy=n, axis="packets", point=p, attack_n=int(atk.sum()), cum_detect=int((atk & a[n] & (st <= p)).sum())))
                for s in SECONDS:
                    curve_rows.append(dict(pcap=cap, seed=seed, policy=n, axis="seconds", point=s, attack_n=int(atk.sum()), cum_detect=int((atk & a[n] & (t[n] <= s)).sum())))
            trans_rows.append(dict(pcap=cap, seed=seed, extra_detect_vs_fixed10=int((atk & a["continuous"] & ~a["fixed_k10"]).sum()),
                                   lost_vs_fixed10=int((atk & a["fixed_k10"] & ~a["continuous"]).sum()),
                                   new_false_alarm_vs_fixed10=int((ben & a["continuous"] & ~a["fixed_k10"]).sum()),
                                   wrong_first_alert_type=int((atk & a["continuous"] & (pols["continuous"].predicted.to_numpy() != actual)).sum())))
            dc = pols["continuous"][m & a["continuous"]]
            for (lab, k_), c in dc.assign(label=actual[m & a["continuous"]]).groupby(["label", "stage_k"]).size().items():
                firstk_rows.append(dict(pcap=cap, seed=seed, label=lab, first_alert_k=int(k_), rows=int(c)))
            sel_rows = new[m].assign(seed=seed)[["pcap", "flow_id", "label", "seed"]].reset_index(drop=True)
            for n in ("fixed_k10", "continuous"):
                dd = pols[n][m].reset_index(drop=True)
                keep = (sel_rows.label != "benign").to_numpy() | (dd.status != "decided").to_numpy() | alarm(dd)
                kept.append(sel_rows[keep].assign(policy=n, status=dd.status[keep].to_numpy(), stage_k=dd.stage_k[keep].to_numpy(), predicted=dd.predicted[keep].to_numpy(),
                                                   padded=dd.padded[keep].to_numpy(), time=t[n][m][keep]))
            mm = {r["policy"]: r for r in metrics_rows if r["pcap"] == cap and r["seed"] == seed}
            lab = new[atk].label.iloc[0] if atk.any() else None
            hit = (lambda r: r[f"hit_{lab}"]) if lab else (lambda r: 0)
            cum = lambda n: tuple(int((atk & a[n] & (pols[n].stage_k.to_numpy() <= p)).sum()) for p in POINTS)
            per_capture_seed[cap].append(dict(
                common=int(common.sum()), benign_n=int(ben.sum()), attack_n=int(atk.sum()),
                det_cont=mm["continuous"]["detected"], det_fixed=mm["fixed_k10"]["detected"], type_cont=hit(mm["continuous"]), type_fixed=hit(mm["fixed_k10"]),
                fp_cont=mm["continuous"]["fp"], fp_fixed=mm["fixed_k10"]["fp"],
                median_diff=time_rows[-1]["median_diff"] if common.sum() else float("inf"), cum_cont=cum("continuous"), cum_fixed=cum("fixed_k10")))
        del proba
    out.mkdir(parents=True)
    pd.DataFrame(metrics_rows).to_csv(out / "capture_metrics.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(out / "early_curves.csv", index=False)
    pd.DataFrame(time_rows).to_csv(out / "time_diff.csv", index=False)
    pd.DataFrame(trans_rows).to_csv(out / "transitions_vs_fixed10.csv", index=False)
    pd.DataFrame(firstk_rows).to_csv(out / "first_alert_k.csv", index=False)
    pd.concat(kept, ignore_index=True).to_csv(DATA_DIR / "predictions" / f"{PREFIX}eval_{args.run_id}_decisions.csv.gz", index=False)
    judgments = {c: judge_capture(per_capture_seed[c]) for c in captures}
    overall = overall_judgment(list(judgments.values()))
    for c in captures:
        judge_rows.append(dict(pcap=c, judgment=judgments[c], **{f"seed{s}_{k}": v for s, r in zip(SEEDS, per_capture_seed[c]) for k, v in r.items()}))
    pd.DataFrame(judge_rows).to_csv(out / "judgment_by_capture.csv", index=False)
    (out / "judgment.json").write_text(json.dumps(dict(
        run_id=args.run_id, sel_run_id=args.sel_run_id, new_run_id=args.new_run_id, tau=tau, k_start=k_start, judgments=judgments, overall=overall,
        eval_rows=int(len(new)), new_flows_sha256=sha256_file(new_path), train_inputs={n: sha256_file(p) for n, p in train_paths.items()},
        code_sha256={f"src/track_b/{n}.py": sha256_file(Path(__file__).with_name(f"{n}.py")) for n in ("continuous_eval", "staged")},
        note="τ·k_start는 선택 자료에서 고정한 값. 분모는 payload>0 443 연결. 모델은 저장하지 않고 같은 시드로 다시 학습"), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(judgments=judgments, overall=overall), ensure_ascii=False))
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
