import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.track_b.dashboard import InputError, analyze, check_pcap, guess_protocol, load_model
from src.track_b.staged import LABELS

DATA = Path(os.environ.get("DATA_DIR", "/nonexistent"))
MODEL_DIR = DATA / "models" / "track_b_v2_continuous"


@pytest.mark.skipif(not (MODEL_DIR / "golden.csv").exists(), reason="모델 파일 없음(DATA_DIR)")
def test_matches_golden():
    """대시보드 판정·확률이 b/staged가 저장한 golden과 연결 단위로 같다."""
    models, meta = load_model(MODEL_DIR)
    golden = pd.read_csv(MODEL_DIR / "golden.csv", keep_default_na=False)
    out = analyze(DATA / meta["golden"]["pcap"], models, meta)
    tls = [c for c in out["connections"] if c["start"] is not None]
    assert len(tls) == len(golden)
    for c, g in zip(tls, golden.itertuples()):
        assert c["client"] == f"{g.client_ip}:{g.client_port}"
        assert c["status"] == g.status
        if g.status in ("attack", "suspect"):
            assert c["type"] == g.predicted and c["decided_k"] == int(g.stage_k)
        for ch in c["checks"]:
            for lab in LABELS:
                assert abs(ch["p"][lab] - float(getattr(g, f"p_k{ch['k']}_{lab}"))) < 1e-3


def test_rejects_pcapng(tmp_path):
    p = tmp_path / "a.pcapng"
    p.write_bytes(b"\x0a\x0d\x0d\x0a" + b"\0" * 40)
    with pytest.raises(InputError, match="pcapng"):
        check_pcap(p)


def test_guess_protocol():
    assert guess_protocol("TCP", (1, 443), b"\x17\x03\x03\x00\x10\x00") is None  # 중간부터 잡힌 TLS → 보류
    assert guess_protocol("TCP", (1, 22), b"SSH-2.") == "SSH"
    assert guess_protocol("TCP", (1, 80), b"") == "TCP(데이터 없음)"
    assert guess_protocol("UDP", (5000, 443), b"\xc3\x00") == "QUIC"
    assert guess_protocol("UDP", (5000, 53), b"\x12\x34") == "DNS"
