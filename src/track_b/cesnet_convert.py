"""[탐색적, prereg §15 예정] CESNET flows.csv를 HIKARI 입력 형식(seq_0..29)으로 바꿔 processed에 저장한다. 점수는 계산하지 않는다.
행 선택(시작이 보이고 양방향) → 시나리오·캡처별 표본(공격 300, 정상 2,000, 시드 0) → seq 변환. 학습/시험 배정은 split_of.

Run: uv run python -m src.track_b.cesnet_convert --run-id <ID>
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.results import sha256_file
from src.track_b.cesnet_pool import keep_row, parse_ppi, sample_rows, split_of, to_seq

COLS = ["PPI_PKT_DIRECTIONS", "PPI_PKT_LENGTHS", "SCENARIO", "CLASS"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    from src.common.config import DATA_DIR

    src = DATA_DIR / "raw" / "cesnet_https_bruteforce" / "extracted" / "flows.csv"
    out_dir = DATA_DIR / "processed" / f"track_b_cesnet_pool_{args.run_id}"
    if out_dir.exists():
        raise FileExistsError("기존 결과를 덮어쓰지 않습니다")
    kept, seen = [], {}
    for chunk in pd.read_csv(src, usecols=COLS, chunksize=200_000):
        for s, g in chunk.groupby("SCENARIO"):
            seen[s] = seen.get(s, 0) + len(g)
        dirs = chunk.PPI_PKT_DIRECTIONS.map(parse_ppi)
        lens = chunk.PPI_PKT_LENGTHS.map(parse_ppi)
        ok = np.array([keep_row(d, l) for d, l in zip(dirs, lens)])
        sub = chunk[ok].copy()
        sub["_dirs"], sub["_lens"] = dirs[ok], lens[ok]
        kept.append(sub)
    df = pd.concat(kept)
    after_filter = df.groupby("SCENARIO").size().to_dict()
    df = sample_rows(df, attack_cap=300, benign_cap=2000, seed=0)
    seq = np.stack([to_seq(d, l) for d, l in zip(df._dirs, df._lens)])
    out = pd.DataFrame(seq, columns=[f"seq_{i}" for i in range(30)])
    out.insert(0, "scenario", df.SCENARIO.to_numpy())
    out.insert(1, "label", np.where(df.CLASS.to_numpy() == 1, "bruteforce_https", "benign"))
    out.insert(2, "part", [split_of(s) for s in df.SCENARIO])
    out.insert(3, "payload_packets", [len(d) for d in df._dirs])
    out_dir.mkdir(parents=True)
    out.to_csv(out_dir / "rows.csv", index=False)
    summary = out.groupby(["part", "label"]).size().to_dict()
    (out_dir / "metadata.json").write_text(json.dumps(dict(
        run_id=args.run_id, source=str(src.relative_to(DATA_DIR)), source_sha256=sha256_file(src), rows_by_scenario_before_filter=seen,
        rows_by_scenario_after_filter=after_filter, sampled_rows=len(out), part_label_counts={f"{a}|{b}": int(c) for (a, b), c in summary.items()},
        caps=dict(attack=300, benign=2000, seed=0), code_sha256={f"src/track_b/{n}.py": sha256_file(Path(__file__).with_name(f"{n}.py")) for n in ("cesnet_convert", "cesnet_pool")},
        note="점수 없음. 시작이 보이고 양방향인 행만, 라벨은 CLASS 열(1=bruteforce_https)"), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(sampled=len(out), part_label=summary.__repr__()), ensure_ascii=False))
    print("after filter:", after_filter)


if __name__ == "__main__":
    main()
