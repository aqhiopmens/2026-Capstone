"""[탐색적, prereg §16] Stratosphere C&C 평가의 분할·모집단·입력 함수 (점수 계산은 stratosphere_run.py)."""

import re

import numpy as np
import pandas as pd

from src.track_b.cesnet_pool import burst

TRAIN_C2 = {"B261-2", "B247-1", "B243-1", "B244-1", "B246-1", "B248-1", "B249-1", "B260-1"}
TEST_C2 = {"B238-1", "B239-1", "B240-1", "B241-1", "B242-1", "B265-1", "B266-1", "B267-1", "B273-1", "B324-1", "B325-1",
           "B327-1", "B227-1", "B228-1", "B257-1", "B263-1", "B322-1", "B326-1", "B346-1"}
TRAIN_BENIGN = {"N14", "N21", "N24", "N25", "N26"}
TEST_BENIGN = {"N20", "N23", "N27", "N28", "N29", "N33"}
CONTROL = {"B153-1": "c2", "N18": "benign"}
FAMILY = {c: "TrickBot" for c in ("B261-2", "B247-1", "B243-1", "B244-1", "B238-1", "B239-1", "B240-1", "B241-1", "B242-1",
                                  "B265-1", "B266-1", "B267-1", "B273-1", "B324-1", "B325-1", "B327-1")}
FAMILY.update({c: "Dridex" for c in ("B246-1", "B248-1", "B249-1", "B260-1", "B227-1", "B228-1", "B257-1", "B263-1",
                                     "B322-1", "B326-1", "B346-1")})


def capture_id(pcap):
    """`CTU-Malware-Capture-Botnet-261-2/x.pcap` → `B261-2`, `CTU-Normal-21/x` → `N21`, `Botnet-153-1/x` → `B153-1`."""
    folder = pcap.split("/")[0]
    m = re.search(r"Botnet-(\d+(?:-\d+)?)$", folder)
    if m:
        return "B" + m.group(1)
    m = re.search(r"Normal-(\d+)", folder)
    return "N" + m.group(1)


def assign(cap):
    """캡처 → (역할, 라벨). 역할: train / test / control(보고만) / excluded."""
    if cap in TRAIN_C2:
        return "train", "c2"
    if cap in TEST_C2:
        return "test", "c2"
    if cap in TRAIN_BENIGN:
        return "train", "benign"
    if cap in TEST_BENIGN:
        return "test", "benign"
    if cap in CONTROL:
        return "control", CONTROL[cap]
    return "excluded", None


def has_server_payload(seq, k):
    """첫 k개 값 중 서버→클라이언트(음수)가 하나라도 있는 연결 (주 모집단)."""
    return (np.asarray(seq)[:, :k] < 0).any(axis=1)


def prepare(seq, k):
    """burst(앞 k개 같은 방향 연속 합침) 후 첫 값(ClientHello 길이)을 0으로 — prereg §16 입력."""
    x = burst(np.asarray(seq), k)
    x[:, 0] = 0
    return x


def unseen_mask(x, server_ip, train_x, train_c2_ips):
    """벡터가 학습 벡터 어디에도 없고 서버 IP도 학습 C&C 서버가 아닌 연결."""
    seen = set(map(tuple, np.asarray(train_x)))
    new_vec = np.array([tuple(r) not in seen for r in np.asarray(x)])
    new_ip = np.array([ip not in train_c2_ips for ip in server_ip])
    return new_vec & new_ip


def sample_cap(df, n, seed=0):
    """캡처(`cap` 열)마다 최대 n행을 시드 고정으로 뽑는다. 원래 순서 유지."""
    parts = [g if len(g) <= n else g.sample(n=n, random_state=seed).sort_index() for _, g in df.groupby("cap", sort=False)]
    return pd.concat(parts)


def balanced_error(y, pred):
    """1 − (재현율 + 특이도)/2. y·pred는 1(c2)·0(benign)."""
    y, pred = np.asarray(y), np.asarray(pred)
    return 1 - ((pred[y == 1] == 1).mean() + (pred[y == 0] == 0).mean()) / 2
