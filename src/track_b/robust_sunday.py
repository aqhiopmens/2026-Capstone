"""[prereg §18 Sunday 독립 확인, §19 후보] 고정한 두 정책을 Sunday 2022-04-10 HTTPS의 같은 연결에서 한 번 비교한다(재실행·재튜닝 금지).
v2 정책: base 입력, 시드 0, τ 0.86/0.45/0.72, k_start 4. 후보: AUG2(증강 MSS 1,320·1,360·1,420), 시드 0, τ_공격 0.91·k_start 4·τ_정상 0.50·의심 꺼짐.
통과하면 후보의 시드 0 per-k 모델을 DATA_DIR/models에 저장한다(대시보드 인계용).

Run: uv run python -m src.track_b.robust_sunday --sunday-run-id 2026-11-16_sunday --cont-run-id 2026-11-14_v1 --new-run-id 2026-11-14_v1 --flows-run-id 2026-11-02_v1 --xml-flows-run-id 2026-10-31_v3 --probing-run-id 2026-11-08_v1 --run-id 2026-11-16_v1
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd

from src.common.models import make_model
from src.common.results import sha256_file
from src.track_b.robust_cont import SEQ, selection_rows
from src.track_b.robust_inputs import augment, make_input
from src.track_b.staged import ATTACK, LABELS, NORMAL, SUSPECT, decide_tiers

STAGES, SEED = tuple(range(1, 21)), 0
V2 = dict(attack=0.86, suspect=0.45, benign=0.72, k_start=4)
NEW = dict(attack=0.91, suspect=0.91, benign=0.50, k_start=4)
AUG_MSS = (1320, 1360, 1420)
GAIN, FP_LIMIT = 0.20, 0.0005


def fit_models(raw_tr, y_tr, candidate):
    models = []
    for k in STAGES:
        m = make_model("rf", seed=SEED, workers=2).fit(make_input(raw_tr, k, candidate), y_tr)
        assert tuple(m.classes_) == LABELS
        models.append(m)
    return models


def proba(models, raw, candidate):
    return np.stack([m.predict_proba(make_input(raw, k, candidate)) for k, m in zip(STAGES, models)], axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sunday-run-id", "cont-run-id", "new-run-id", "flows-run-id", "xml-flows-run-id", "probing-run-id", "run-id"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    from src.common.config import DATA_DIR

    root = Path(__file__).resolve().parents[2]
    out = root / "outputs/results" / f"track_b_robust_sunday_{args.run_id}"
    if out.exists():
        raise FileExistsError("Sunday 확인은 한 번만 합니다. 기존 결과가 있습니다")
    prereg = Path(r"C:\Users\kyle1\projects\2026-Capstone\docs\track_b_staged_prereg.md")
    train, _, _, _ = selection_rows(args, DATA_DIR)
    raw_tr, y_tr = train[SEQ].to_numpy().astype(int), train.label.to_numpy()
    sun_path = DATA_DIR / "processed" / f"track_b_continuous_new_{args.sunday_run_id}" / "flows.csv"
    sun = pd.read_csv(sun_path, keep_default_na=False)
    sun["end_s"] = pd.to_numeric(sun.end_s, errors="coerce")
    has_input = (sun.payload_packets > 0).to_numpy()
    s = sun[has_input].reset_index(drop=True)
    raw = s[SEQ].to_numpy().astype(int)
    pay, end, mid, actual = s.payload_packets.to_numpy(), s.end_s.notna().to_numpy(), s.midstream.astype(int).astype(bool).to_numpy(), s.label.to_numpy()

    base_models = fit_models(raw_tr, y_tr, "base")
    xa, ya = augment(raw_tr, y_tr, AUG_MSS)
    cand_models = fit_models(xa, ya, "AUG")
    res = {}
    for name, models, cand, t in (("v2", base_models, "base", V2), ("aug2", cand_models, "AUG", NEW)):
        d = decide_tiers(proba(models, raw, cand), pay, end, mid, t["attack"], t["suspect"], t["benign"], t["k_start"])
        st = d.status.to_numpy()
        att, ben = actual != "benign", actual == "benign"
        res[name] = dict(attack_n=int(att.sum()), detected=int((st[att] == ATTACK).sum()), detection=float((st[att] == ATTACK).mean()),
                         type_hit=int(((st == ATTACK) & (d.predicted.to_numpy() == actual))[att].sum()),
                         benign_n=int(ben.sum()), fp=int((st[ben] == ATTACK).sum()), fp_rate=float((st[ben] == ATTACK).mean()),
                         statuses={lab: {k: int(v) for k, v in pd.Series(st[actual == lab]).value_counts().items()} for lab in np.unique(actual)})
        if name == "aug2":
            models_saved = cand_models
    gain = res["aug2"]["detection"] - res["v2"]["detection"]
    passed = bool(gain >= GAIN and res["aug2"]["fp_rate"] <= FP_LIMIT)
    verdict = dict(gain=gain, passed=passed, normals_below_2000=res["aug2"]["benign_n"] < 2000,
                   no_input_connections=int((~has_input).sum()), one_sided_inputs=0,
                   label_basis="HIKARI 제공 ALLFLOWMETER_HIKARI2022.csv와 연결 단위 대조 일치(정상 77 Benign, 공격 2,047 Bruteforce, 충돌 0)")
    out.mkdir(parents=True)
    model_dir = None
    if passed:
        model_dir = DATA_DIR / "models" / f"track_b_hikari_aug2_{args.run_id}"
        model_dir.mkdir(parents=True)
        joblib.dump(models_saved, model_dir / "models_k1_20.joblib")
        (model_dir / "metadata.json").write_text(json.dumps(dict(
            candidate="AUG2", input="앞 k개 원본 seq(방향 부호 길이), 30칸 0 채움", aug_mss=list(AUG_MSS), seed=SEED, stages=list(STAGES), labels=list(LABELS),
            tau=NEW, suspect_disabled=True, prereg_sha256=sha256_file(prereg), sunday=verdict), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "result.json").write_text(json.dumps(dict(policies=res, verdict=verdict, model_dir=str(model_dir) if model_dir else None), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "metadata.json").write_text(json.dumps(dict(
        run_id=args.run_id, created=datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"), seed=SEED, v2_policy=V2, new_policy=NEW,
        prereg_sha256=sha256_file(prereg), sunday_flows_sha256=sha256_file(sun_path),
        code_sha256={f"src/track_b/{n}.py": sha256_file(Path(__file__).with_name(f"{n}.py")) for n in ("robust_sunday", "robust_inputs", "robust_cont", "staged")},
        note="prereg §18 Sunday 독립 확인 1회. 재실행 금지"), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(policies=res, verdict=verdict), ensure_ascii=False, indent=1))
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
