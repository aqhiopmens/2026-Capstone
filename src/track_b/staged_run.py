"""HIKARI 연속 판정 1단계 실행: v2와 같은 입력·분할로 k=1..20 RF(시드 0,1,2)를 학습해 시험 행 확률을 저장하고,
k=5·10 argmax가 v2 저장 예측과, 확률이 이전 실행(--prev-run-id)과 행 단위로 같은지 대조한다. 점수(재현율·F1)는 계산하지 않는다(τ 선택 전 규칙, docs/track_b_staged_prereg.md).

Run: uv run python -m src.track_b.staged_run --flows-run-id 2026-11-02_v1 --xml-flows-run-id 2026-10-31_v3 --probing-run-id 2026-11-08_v1 --v2-run-id 2026-11-08_v2 --prev-run-id 2026-11-14_v1 --run-id <ID>
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.results import sha256_file
from src.track_b.four_class import COLS, XML, assign_parts, features
from src.track_b.https_unseen import run_environment
from src.track_b.staged import LABELS, fit_proba

STAGES, SEEDS = tuple(range(1, 21)), (0, 1, 2)
KS_CHECK = (5, 10)  # v2·이전 실행과 대조하는 시점
PREV_STAGES = (5, 10, 20)
PREFIX = "track_b_continuous_"
# prereg §1에 적은 선택 자료 분모(11/14 v2 행별 집계). 어긋나면 입력이 달라진 것이므로 멈춘다.
EXPECTED = dict(total=52642, benign=33486, attack=19156, bruteforce_https=5484, https_existing=1533, https_new_victim=3951,
                bruteforce_xml=3925, probing=9747)


def check_denominators(test):
    attack = test.label != "benign"
    got = dict(total=len(test), benign=int((~attack).sum()), attack=int(attack.sum()),
               bruteforce_https=int((test.label == "bruteforce_https").sum()),
               https_existing=int((test.source == "https_0416").sum() - ((test.source == "https_0416") & ~attack).sum()),
               https_new_victim=int((test.source == "https_0416_new_victim").sum()),
               bruteforce_xml=int((test.label == "bruteforce_xml").sum()), probing=int((test.label == "probing").sum()))
    if got != EXPECTED:
        raise AssertionError(f"선택 자료 분모 불일치: {got} != {EXPECTED}")
    return got


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flows-run-id", required=True)
    parser.add_argument("--xml-flows-run-id", required=True)
    parser.add_argument("--probing-run-id", required=True)
    parser.add_argument("--v2-run-id", required=True)
    parser.add_argument("--prev-run-id", required=True, help="확률 대조용 이전 실행(track_b_staged_<ID>/proba.npy, 단계 5·10·20)")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    from src.common.config import DATA_DIR

    root = Path(__file__).resolve().parents[2]
    out = root / "outputs/results" / f"{PREFIX}{args.run_id}"
    data_out = DATA_DIR / "predictions" / f"{PREFIX}{args.run_id}"
    if out.exists() or data_out.exists():
        raise FileExistsError("기존 결과를 덮어쓰지 않습니다. 다른 run-id를 지정하세요")
    paths = dict(https=DATA_DIR / "processed" / f"track_b_https_{args.flows_run_id}" / "flows.csv",
                 xml=DATA_DIR / "processed" / f"track_b_{args.xml_flows_run_id}" / "flows.csv",
                 probing=DATA_DIR / "processed" / f"track_b_https_probing_{args.probing_run_id}" / "flows.csv")
    load = lambda p: pd.read_csv(p, usecols=COLS, keep_default_na=False).query("payload_packets > 0")
    https, xml, probing = (load(paths[n]) for n in ("https", "xml", "probing"))
    xml = xml.assign(label=xml.label.replace({"bruteforce_xml": XML}))
    data, boundary = assign_parts(https, xml, probing)
    data = data.reset_index(drop=True)
    train, test = data[data.part == "train"], data[data.part == "test"].reset_index(drop=True)
    denominators = check_denominators(test)

    proba = np.zeros((len(SEEDS), len(test), len(STAGES), len(LABELS)))
    for si, seed in enumerate(SEEDS):
        for ki, k in enumerate(STAGES):
            proba[si, :, ki, :] = fit_proba(seed, features(train, k, "seq"), train.label.to_numpy(), features(test, k, "seq"))
            print("fit", seed, k, flush=True)

    v2_path = DATA_DIR / "predictions" / f"track_b_four_class_{args.v2_run_id}" / "predictions.csv.gz"
    v2 = pd.read_csv(v2_path, keep_default_na=False).query("model == 'rf' and kind == 'seq'")
    rows = []
    for si, seed in enumerate(SEEDS):
        for k in KS_CHECK:
            ki = STAGES.index(k)
            mine = pd.DataFrame(dict(pcap=test.pcap, flow_id=test.flow_id, mine=np.array(LABELS)[proba[si, :, ki, :].argmax(axis=1)]))
            ref = v2[(v2.seed == seed) & (v2.k == k)][["pcap", "flow_id", "predicted"]]
            merged = mine.merge(ref, on=["pcap", "flow_id"], how="outer", indicator=True, validate="one_to_one")
            both = merged[merged._merge == "both"]
            rows.append(dict(seed=seed, k=k, test_rows=len(test), v2_rows=len(ref), matched_keys=len(both),
                             left_only=int((merged._merge == "left_only").sum()), right_only=int((merged._merge == "right_only").sum()),
                             label_equal=int((both.mine == both.predicted).sum()), label_diff=int((both.mine != both.predicted).sum())))
    match = pd.DataFrame(rows)

    prev = np.load(DATA_DIR / "predictions" / f"track_b_staged_{args.prev_run_id}" / "proba.npy")
    prow = [dict(seed=seed, k=k, max_abs_diff=float(np.abs(proba[si, :, STAGES.index(k), :] - prev[si, :, PREV_STAGES.index(k), :]).max()),
                 identical=bool(np.array_equal(proba[si, :, STAGES.index(k), :], prev[si, :, PREV_STAGES.index(k), :])))
            for si, seed in enumerate(SEEDS) for k in KS_CHECK]
    prev_match = pd.DataFrame(prow)

    reach = test.assign(**{f"reached_k{k}": test.payload_packets >= k for k in STAGES}).groupby(["source", "label"]).agg(
        rows=("label", "size"), **{f"reached_k{k}": (f"reached_k{k}", "sum") for k in STAGES}).reset_index()

    out.mkdir(parents=True)
    data_out.mkdir(parents=True)
    match.to_csv(out / "v2_match.csv", index=False)
    prev_match.to_csv(out / "prev_proba_match.csv", index=False)
    reach.to_csv(out / "reach_by_source.csv", index=False)
    np.save(data_out / "proba.npy", proba)  # (시드, 시험 행, 시점 k=1..20, LABELS 순서)
    test[["pcap", "flow_id", "source", "label", "payload_packets", "start_ts", "duration"]].to_csv(data_out / "test_rows.csv", index=False)
    (out / "metadata.json").write_text(json.dumps(dict(
        run_id=args.run_id, v2_run_id=args.v2_run_id, stages=list(STAGES), seeds=list(SEEDS), labels=list(LABELS), denominators=denominators,
        probing_boundary_ts=boundary, inputs={n: dict(path=str(p.relative_to(DATA_DIR)), sha256=sha256_file(p)) for n, p in paths.items()},
        v2_predictions_sha256=sha256_file(v2_path), prev_run_id=args.prev_run_id, proba_sha256=sha256_file(data_out / "proba.npy"),
        code_sha256={f"src/track_b/{n}.py": sha256_file(Path(__file__).with_name(f"{n}.py")) for n in ("staged_run", "staged", "four_class")},
        environment=run_environment(root),
        note="점수는 계산하지 않음. 확률은 (시드, 시험 행, 단계, LABELS 순서). v2와 같은 입력·분할·RF 설정"), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.set_option("display.width", 200)
    print(match.to_string(index=False))
    print(prev_match.to_string(index=False))
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
