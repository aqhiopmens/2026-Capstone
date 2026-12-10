"""[prereg §18 1단계] HIKARI 4클래스 후보 입력 선별: 고정 k=10 argmax, 시드 0·1·2, 선택 자료 3조각(2022 미사용).
① 안전: v2 시험(새 피해자 제외) + SCANCMS 05-02_1659 ② 새 피해자 HTTPS ③ ①의 v2 시험을 MSS 1,380·1,400으로 재분할한 복사본.
탐지 = 공격 행이 정상이 아닌 클래스로 분류, 오탐 = 정상 행이 공격 클래스로 분류. 기준은 prereg §18 그대로.

Run: uv run python -m src.track_b.robust_screen --new-run-id 2026-11-14_v1 --flows-run-id 2026-11-02_v1 --xml-flows-run-id 2026-10-31_v3 --probing-run-id 2026-11-08_v1 --run-id 2026-11-16_v1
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
from src.track_b.four_class import ATTACKS, COLS, XML, assign_parts
from src.track_b.https_flows import BENIGN
from src.track_b.robust_inputs import CANDIDATES, augment, make_input
from src.track_b.variants import resegment

K, SEEDS, STRESS_MSS, AUG_MSS = 10, (0, 1, 2), (1380, 1400), (1448, 1460)
FP_LIMIT, DROP, GAIN_MEAN, GAIN_SEED, SMALL = 0.0005, 0.01, 0.20, 0.10, 2000
SEQ = [f"seq_{i}" for i in range(30)]
SCANCMS = "Sunday_2021-05-02_1659.pcap"
NEW_VICTIM = "https_0416_new_victim"


def fit_predict(seed, x, y, x_test):
    return make_model("rf", seed=seed, workers=2).fit(x, y).predict(x_test)


def counts(pred, actual):
    rows = []
    ben = actual == BENIGN
    rows.append(dict(cls=BENIGN, n=int(ben.sum()), alarm=int((pred[ben] != BENIGN).sum()), hit=int((pred[ben] == BENIGN).sum())))
    for c in ATTACKS:
        m = actual == c
        rows.append(dict(cls=c, n=int(m.sum()), alarm=int((pred[m] != BENIGN).sum()), hit=int((pred[m] == c).sum())))
    return rows


def first_client(x):
    out = np.zeros_like(x)
    rows = np.flatnonzero((x > 0).any(axis=1))
    cols = (x[rows] > 0).argmax(axis=1)
    out[rows, 0] = x[rows, cols]
    return out[:, :1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("new-run-id", "flows-run-id", "xml-flows-run-id", "probing-run-id", "run-id"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--candidates", default=",".join(CANDIDATES), help="쉼표 구분, base는 항상 포함")
    parser.add_argument("--aug-mss", default=",".join(map(str, AUG_MSS)), help="AUG 증강 MSS(쉼표 구분, §19는 1320,1360,1420)")
    args = parser.parse_args()
    cands = ["base"] + [c for c in args.candidates.split(",") if c != "base"]
    aug_mss = tuple(int(v) for v in args.aug_mss.split(","))
    if set(aug_mss) & set(STRESS_MSS):
        raise ValueError("스트레스 MSS는 증강에 쓰지 않습니다")
    from src.common.config import DATA_DIR

    root = Path(__file__).resolve().parents[2]
    out = root / "outputs/results" / f"track_b_robust_screen_{args.run_id}"
    if out.exists():
        raise FileExistsError("기존 결과를 덮어쓰지 않습니다")
    prereg = Path(r"C:\Users\kyle1\projects\2026-Capstone\docs\track_b_staged_prereg.md")
    paths = dict(https=DATA_DIR / "processed" / f"track_b_https_{args.flows_run_id}" / "flows.csv",
                 xml=DATA_DIR / "processed" / f"track_b_{args.xml_flows_run_id}" / "flows.csv",
                 probing=DATA_DIR / "processed" / f"track_b_https_probing_{args.probing_run_id}" / "flows.csv",
                 new=DATA_DIR / "processed" / f"track_b_continuous_new_{args.new_run_id}" / "flows.csv")
    load = lambda p: pd.read_csv(p, usecols=COLS, keep_default_na=False).query("payload_packets > 0")
    https, xml, probing = (load(paths[n]) for n in ("https", "xml", "probing"))
    xml = xml.assign(label=xml.label.replace({"bruteforce_xml": XML}))
    data, _ = assign_parts(https, xml, probing)
    train, sel = data[data.part == "train"].reset_index(drop=True), data[data.part == "test"].reset_index(drop=True)
    new = pd.read_csv(paths["new"], keep_default_na=False)
    scan = new[(new.pcap == SCANCMS) & (new.payload_packets > 0)].reset_index(drop=True)   # 2022 행은 읽고 바로 버린다(쓰지 않음)
    del new

    raw_tr, y_tr = train[SEQ].to_numpy().astype(int), train.label.to_numpy()
    safe_v2 = (sel.source != NEW_VICTIM).to_numpy()
    raws = {"v2_safe": sel[SEQ].to_numpy().astype(int)[safe_v2], "scancms": scan[SEQ].to_numpy().astype(int),
            "new_victim": sel[SEQ].to_numpy().astype(int)[~safe_v2]}
    actual = {"v2_safe": sel.label.to_numpy()[safe_v2], "scancms": scan.label.to_numpy(), "new_victim": sel.label.to_numpy()[~safe_v2]}
    for m in STRESS_MSS:
        raws[f"stress_{m}"] = resegment(raws["v2_safe"], mss=m, n=30)
        actual[f"stress_{m}"] = actual["v2_safe"]

    rows = []
    for cand in cands:
        x_tr, y = (augment(raw_tr, y_tr, aug_mss) if cand.startswith("AUG") else (raw_tr, y_tr))
        x_tr = make_input(x_tr, K, cand)
        x_te = {s: make_input(r, K, cand) for s, r in raws.items()}
        for seed in SEEDS:
            model = make_model("rf", seed=seed, workers=2).fit(x_tr, y)
            for s, x in x_te.items():
                for r in counts(model.predict(x), actual[s]):
                    rows.append(dict(model=cand, seed=seed, slice=s, **r))
            print("done", cand, seed, flush=True)
    # 지름길 진단(보고만): 첫 클라이언트 길이 단독, 서버 길이만
    base_tr = make_input(raw_tr, K, "base")
    for tag, f in (("diag_first_client", first_client), ("diag_server_only", lambda x: np.where(x < 0, x, 0))):
        for seed in SEEDS:
            model = make_model("rf", seed=seed, workers=2).fit(f(base_tr), y_tr)
            for s in ("new_victim", "v2_safe") + tuple(f"stress_{m}" for m in STRESS_MSS):
                for r in counts(model.predict(f(make_input(raws[s], K, "base"))), actual[s]):
                    rows.append(dict(model=tag, seed=seed, slice=s, **r))

    res = pd.DataFrame(rows)
    res["rate"] = res.alarm / res.n.where(res.n > 0)
    out.mkdir(parents=True)
    res.to_csv(out / "per_slice.csv", index=False)

    def rate(model, seed, slc, cls):
        r = res[(res.model == model) & (res.seed == seed) & (res.slice == slc) & (res.cls == cls)]
        return float(r.alarm.sum() / r.n.sum()) if r.n.sum() else float("nan")

    crit = {}
    for cand in cands[1:]:
        per_seed = []
        for seed in SEEDS:
            # ① 안전: 클래스별 탐지 하락(v2 시험 + SCANCMS 합산) ≤1%p, 정상 오탐 ≤0.05%(합산), ③ 정상 오탐 ≤0.05%(MSS별)
            def safe_rate(m, c):
                r = res[(res.model == m) & (res.seed == seed) & res.slice.isin(["v2_safe", "scancms"]) & (res.cls == c)]
                return float(r.alarm.sum() / r.n.sum())
            drops = {c: safe_rate("base", c) - safe_rate(cand, c) for c in ATTACKS}
            fp1 = safe_rate(cand, BENIGN)
            fp3 = {m: rate(cand, seed, f"stress_{m}", BENIGN) for m in STRESS_MSS}
            g2 = rate(cand, seed, "new_victim", "bruteforce_https") - rate("base", seed, "new_victim", "bruteforce_https")
            g3 = float(np.mean([rate(cand, seed, f"stress_{m}", c) - rate("base", seed, f"stress_{m}", c) for m in STRESS_MSS for c in ATTACKS]))
            safe = all(d <= DROP for d in drops.values()) and fp1 <= FP_LIMIT and all(v <= FP_LIMIT for v in fp3.values())
            per_seed.append(dict(seed=seed, drops=drops, fp_safe=fp1, fp_stress=fp3, gain_new_victim=g2, gain_stress=g3, safe=safe))
        g2s, g3s = [p["gain_new_victim"] for p in per_seed], [p["gain_stress"] for p in per_seed]
        pass2 = np.mean(g2s) >= GAIN_MEAN and min(g2s) >= GAIN_SEED
        pass3 = np.mean(g3s) >= GAIN_MEAN and min(g3s) >= GAIN_SEED
        crit[cand] = dict(safe=all(p["safe"] for p in per_seed), pass_new_victim=bool(pass2), pass_stress=bool(pass3),
                          passed=bool(all(p["safe"] for p in per_seed) and (pass2 or pass3)),
                          score=float(np.mean([np.mean(g2s), np.mean(g3s)])), per_seed=per_seed)
    order = ["B", "HM", "AUG", "B+HM", "AUG+HM"]
    passed = sorted([c for c in crit if crit[c]["passed"]], key=lambda c: (-round(crit[c]["score"], 6), c.count("+"), order.index(c)))
    summary = dict(ranking=passed, decision=("2단계로" if passed else "v2 유지"))
    (out / "criteria.json").write_text(json.dumps(dict(summary=summary, candidates=crit), ensure_ascii=False, indent=2, default=float) + "\n", encoding="utf-8")
    (out / "metadata.json").write_text(json.dumps(dict(
        run_id=args.run_id, created=datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"), k=K, seeds=list(SEEDS),
        stress_mss=list(STRESS_MSS), aug_mss=list(aug_mss), candidates=cands, limits=dict(fp=FP_LIMIT, drop=DROP, gain_mean=GAIN_MEAN, gain_seed=GAIN_SEED),
        prereg_sha256=sha256_file(prereg), inputs={n: sha256_file(p) for n, p in paths.items()},
        code_sha256={f"src/track_b/{n}.py": sha256_file(Path(__file__).with_name(f"{n}.py")) for n in ("robust_screen", "robust_inputs", "variants", "four_class")},
        rows=dict(train=len(train), **{s: len(a) for s, a in actual.items()}), note="prereg §18 1단계. 2022 캡처 미사용"), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    piv = res[res.model.isin(cands)].groupby(["model", "slice", "cls"]).rate.mean().unstack(["slice"]).round(4)
    print(piv.to_string())
    print(json.dumps({c: {k: v for k, v in d.items() if k != "per_seed"} for c, d in crit.items()}, ensure_ascii=False))
    print(summary)
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
