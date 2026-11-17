"""대시보드 인계용 v2 연속 판정 모델 저장: v2 입력·학습 행으로 k=1..20 RF(시드 0)를 학습해 dict {k: 모델}로 저장하고,
저장한 연속 판정 확률(track_b_continuous_<cont-run-id>/proba.npy, 시드 0)과 일치하는지 확인한다.
golden.csv는 샘플 pcap 하나를 ClientHello 추출기(tls_flows)로 읽어 연결별 기대 상태와 k별 확률을 남긴다.

Run: uv run python -m src.track_b.save_v2_model --cont-run-id 2026-11-14_v1 --new-run-id 2026-11-14_v1 --flows-run-id 2026-11-02_v1 --xml-flows-run-id 2026-10-31_v3 --probing-run-id 2026-11-08_v1 --golden-pcap perf_samples/Friday_2021-04-16_2304_10MiB.pcap
"""

import argparse
import json
import platform
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.common.models import make_model
from src.common.results import sha256_file
from src.track_b.robust_cont import SEQ, selection_rows
from src.track_b.robust_inputs import make_input
from src.track_b.staged import LABELS, decide_tiers
from src.track_b.tls_flows import assemble_tls_flows, flows_to_rows, iter_packets_with_prefix

K, SEED = 20, 0
POLICY = dict(K=K, k_start=4, tau_attack=0.86, tau_suspect=0.45, tau_benign=0.72)
OUT_NAME = "track_b_v2_continuous"


def make_golden(models, gpath):
    """샘플 pcap을 ClientHello 추출기로 읽어 연결별 기대 상태와 k별 확률을 만든다."""
    rows = pd.DataFrame(flows_to_rows(assemble_tls_flows(iter_packets_with_prefix(gpath)), gpath.name))
    rows = rows[rows.payload_packets > 0].reset_index(drop=True)
    g_raw = rows[SEQ].to_numpy().astype(int)
    proba = np.stack([models[k].predict_proba(make_input(g_raw, k, "base")) for k in range(1, K + 1)], axis=1)
    ended = pd.to_numeric(rows.end_s, errors="coerce").notna().to_numpy()
    dec = decide_tiers(proba, rows.payload_packets.to_numpy(), ended, rows.midstream.astype(bool).to_numpy(),
                       POLICY["tau_attack"], POLICY["tau_suspect"], POLICY["tau_benign"], POLICY["k_start"])
    golden = rows[["pcap", "flow_id", "client_ip", "client_port", "server_ip", "server_port", "start_ts", "payload_packets", "midstream", "end_s"]].copy()
    golden = pd.concat([golden, dec[["status", "reason", "stage_k", "predicted"]].reset_index(drop=True)], axis=1)
    return pd.concat([golden, pd.DataFrame({f"p_k{k}_{c}": proba[:, k - 1, j] for k in range(1, K + 1) for j, c in enumerate(LABELS)})], axis=1)


def golden_meta(rel, gpath, golden):
    return dict(pcap=rel, pcap_sha256=sha256_file(gpath), connections=len(golden), status_counts=golden.status.value_counts().to_dict())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cont-run-id", "new-run-id", "flows-run-id", "xml-flows-run-id", "probing-run-id", "golden-pcap"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--golden-only", action="store_true", help="저장된 models.joblib로 golden.csv와 metadata의 golden 항목만 다시 쓴다")
    args = parser.parse_args()
    from src.common.config import DATA_DIR

    out = DATA_DIR / "models" / OUT_NAME
    if args.golden_only:
        models = joblib.load(out / "models.joblib")
        golden = make_golden(models, DATA_DIR / args.golden_pcap)
        golden.to_csv(out / "golden.csv", index=False)
        meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
        meta["golden"] = golden_meta(args.golden_pcap, DATA_DIR / args.golden_pcap, golden)
        (out / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("golden", golden.status.value_counts().to_dict())
        return
    if out.exists():
        raise FileExistsError("기존 모델 폴더를 덮어쓰지 않습니다")
    train, raw, meta, paths = selection_rows(args, DATA_DIR)
    raw_tr, y_tr = train[SEQ].to_numpy().astype(int), train.label.to_numpy()
    models = {}
    for k in range(1, K + 1):
        m = make_model("rf", seed=SEED, workers=2).fit(make_input(raw_tr, k, "base"), y_tr)
        if tuple(m.classes_) != LABELS:
            raise ValueError(f"classes_ {tuple(m.classes_)} != {LABELS}")
        models[k] = m
        print("fit", k, flush=True)

    # 저장 확률(연속 판정 실행, 시드 0)과 대조: v2 시험 행은 selection_rows의 앞 52,642행
    ref = np.load(DATA_DIR / "predictions" / f"track_b_continuous_{args.cont_run_id}" / "proba.npy")[0]
    test_raw = raw[:ref.shape[0]]
    mine = np.stack([models[k].predict_proba(make_input(test_raw, k, "base")) for k in range(1, K + 1)], axis=1)
    diff = float(np.abs(mine - ref).max())
    if diff > 1e-12:
        raise AssertionError(f"저장 확률과 다름: 최대 차이 {diff}")

    golden = make_golden(models, DATA_DIR / args.golden_pcap)

    out.mkdir(parents=True)
    joblib.dump(models, out / "models.joblib")
    golden.to_csv(out / "golden.csv", index=False)
    root = Path(__file__).resolve().parents[2]
    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (out / "metadata.json").write_text(json.dumps(dict(
        name=OUT_NAME, created=datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"), **POLICY, tau_benign_fixed=True,
        classes=list(LABELS), seed=SEED, train_data="HIKARI 2021 v2 학습 행(HTTPS 04-11, XML 04-12, Probing 캡처 앞 70%), payload>0",
        train_rows=len(train), sklearn_version=sklearn.__version__, python=platform.python_version(), source_commit=commit,
        input=dict(length=30, sign="클라이언트→서버 +, 서버→클라이언트 −", payload_only="빈 ACK·재전송 제외", padding="k 이후와 짧은 연결은 0",
                   prefix_k="k 모델 입력은 앞 k개만 남기고 나머지 0(30칸 유지)", extractor="src.track_b.tls_flows.assemble_tls_flows + iter_packets_with_prefix"),
        decision="src.track_b.staged.decide_tiers(proba (n,K,4) classes 순서, payload_packets, ended(RST 또는 양쪽 FIN), midstream, 0.86, 0.45, 0.72, k_start=4)",
        verify=dict(against=f"predictions/track_b_continuous_{args.cont_run_id}/proba.npy seed 0", rows=int(ref.shape[0]), max_abs_diff=diff),
        golden=golden_meta(args.golden_pcap, DATA_DIR / args.golden_pcap, golden),
        models_sha256=sha256_file(out / "models.joblib")), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("verify max diff", diff, "golden", golden.status.value_counts().to_dict())
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
