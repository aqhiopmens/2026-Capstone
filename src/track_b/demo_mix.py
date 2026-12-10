"""대시보드 혼합 예시 pcap 만들기(시연용 데이터, 학습에 쓰지 않은 캡처만 사용).

04-17 캡처의 2분 구간을 그대로 자르고(공격·정상·보류·범위 밖이 자연스럽게 섞임),
다른 공격 유형(HTTPS·Probing), 긴 연결, 늦게 판정된 의심은 그 연결의 패킷만 다른 캡처에서 골라 덧붙인다
(모두 학습에 쓰지 않은 캡처·구간: HTTPS 04-16, Probing 시험 구간, 2022-04-10).
판정을 바꾸려고 패킷을 고치지 않는다: 원래 패킷을 시각 순서로 합칠 뿐이다.

    py -m src.track_b.demo_mix    (DATA_DIR 필요)
"""

import os
import socket
import struct
from pathlib import Path

from src.track_b.dashboard import analyze, load_model

DATA = Path(os.environ["DATA_DIR"])
RAW = DATA / "raw" / "hikari"
BASE = RAW / "Saturday_2021-04-17_0357.pcap"           # XML 무차별 대입 날, 학습 안 함(학습은 04-12)
EXTRA = RAW / "Sunday_2022-04-10_2335_BRUTEFORCE_HTTPS_150s.pcap"
WINDOW = (4525.0, 4545.0)                               # BASE 첫 연결 기준 초: 공격·정상·보류가 고루 있는 20초(한눈에 보이는 크기)
OUT = DATA / "demo_pcaps" / "mixed_demo.pcap"
OUTSIDE_PER_PROTO, OUTSIDE_MAX = 2, 8                   # 범위 밖은 프로토콜마다 2개, 모두 8개까지만(시연에 필요한 만큼)


def records(path):
    """classic pcap 레코드를 (ts, 연결 키 또는 None, 레코드 바이트)로. 키 = 정렬한 두 끝점 문자열(IPv4 TCP·UDP)."""
    data = Path(path).read_bytes()
    pos = 24
    while pos + 16 <= len(data):
        ts_s, ts_u, incl, _ = struct.unpack_from("<IIII", data, pos)
        rec = data[pos:pos + 16 + incl]
        start, pos = pos + 16, pos + 16 + incl
        key = None
        if incl >= 34:
            etype, off = struct.unpack_from(">H", data, start + 12)[0], 14
            if etype == 0x8100:
                etype, off = struct.unpack_from(">H", data, start + 16)[0], 18
            ip = start + off
            if etype == 0x0800 and data[ip + 9] in (6, 17) and incl >= off + 24:
                l4 = ip + (data[ip] & 0x0F) * 4
                sport, dport = struct.unpack_from(">HH", data, l4)
                a = f"{socket.inet_ntoa(data[ip + 12:ip + 16])}:{sport}"
                b = f"{socket.inet_ntoa(data[ip + 16:ip + 20])}:{dport}"
                key = tuple(sorted((a, b)))
        yield ts_s + ts_u / 1e6, key, rec


def spans(result, pick):
    """pick(연결)이 참인 연결의 (키, 시작, 끝)."""
    return [(tuple(sorted((c["client"], c["server"]))), c["start"], c["start"] + c["duration"])
            for c in result["connections"] if c["start"] is not None and pick(c)]


def in_spans(ts, key, sp):
    return key is not None and any(key == k and s - 1e-6 <= ts <= e + 1e-6 for k, s, e in sp)


def first(cs, n):
    return {id(c) for c in sorted(cs, key=lambda c: c["start"])[:n]}


def main():
    models, meta = load_model(DATA / "models" / "track_b_v2_continuous")
    run = lambda path: analyze(path, models, meta)
    picked, notes = [], []

    # 1) 바탕: 04-17 2분 구간 통째로(XML 공격·정상·보류·범위 밖) + 04-17 의심 전부
    base = run(BASE)
    t0 = min(c["start"] for c in base["connections"] if c["start"] is not None)
    lo, hi = t0 + WINDOW[0], t0 + WINDOW[1]
    sp = spans(base, lambda c: c["status"] == "suspect" and c["decided_k"] >= 7)  # 늦게 판정된 의심만
    # 구간 안에서는 TLS로 시작한 연결(중간부터 잡힌 TLS 포함)은 모두, 범위 밖 연결은 몇 개만 남긴다
    keep = {tuple(sorted((c["client"], c["server"]))) for c in base["connections"]}
    proto = {tuple(sorted((o["client"], o["server"]))): o["protocol"] for o in base["outside"] if o["client"]}
    rows = list(records(BASE))
    seen = {}
    for ts, key, _ in rows:
        if lo <= ts < hi and key in proto and key not in keep:
            seen.setdefault(proto[key], [])
            if key not in seen[proto[key]]:
                seen[proto[key]].append(key)
    outside = [k for ks in seen.values() for k in ks[:OUTSIDE_PER_PROTO]][:OUTSIDE_MAX]
    keep |= set(outside)
    picked += [(ts, rec) for ts, key, rec in rows if (lo <= ts < hi and key in keep) or in_spans(ts, key, sp)]
    notes.append(f"04-17 구간 + 의심 {len(sp)} + 범위 밖 {len(outside)}")

    # 2) 추가 연결: (파일, 고르는 조건, 설명). 공격 세 유형, 긴 연결, 늦게 판정된 의심을 채운다.
    for path, choose, label in ADD:
        res = run(path)
        ids = choose([c for c in res["connections"] if c["start"] is not None])
        sp = spans(res, lambda c: id(c) in ids)
        picked += [(ts, rec) for ts, key, rec in records(path) if in_spans(ts, key, sp)]
        notes.append(f"{label} {len(sp)}")

    picked.sort(key=lambda x: x[0])
    with open(OUT, "wb") as f:
        f.write(BASE.read_bytes()[:24])
        for _, rec in picked:
            f.write(rec)
    print(f"{OUT} 패킷 {len(picked):,}개 · " + " · ".join(notes))


DEMO = DATA / "demo_pcaps"
ADD = [
    # HTTPS 무차별 대입: 04-16 64MiB 조각의 공격 5개(데이터 패킷 40개 넘는 긴 연결) + 긴 정상 3개
    (DEMO / "https_0416_64.pcap",
     lambda cs: first([c for c in cs if c["status"] == "attack"], 5) | first([c for c in cs if c["status"] == "normal" and c["payload_packets"] >= 40], 3),
     "HTTPS 공격·긴 정상"),
    # Probing: 시험 구간에서 긴 연결 3개 + 짧은 연결 2개
    (DEMO / "probing_test_64.pcap",
     lambda cs: first([c for c in cs if c["status"] == "attack" and c["payload_packets"] >= 40], 3)
     | first([c for c in cs if c["status"] == "attack" and c["payload_packets"] < 20], 2),
     "Probing 공격"),
    # 늦게 판정된 의심(7·20번째 패킷): 2022-04-10 캡처. 20번째 1건은 실제 공격, 나머지는 실제 정상(의심 = 정상일 수도 있음)
    (EXTRA, lambda cs: {id(c) for c in cs if c["status"] == "suspect" and c["decided_k"] >= 7}, "2022 의심"),
]


if __name__ == "__main__":
    main()
