"""대시보드 분석: pcap 하나 → 연결별 상태(공격/의심/정상/보류/범위 밖) JSON.

판정은 staged.decide_tiers를 그대로 부른다(규칙을 여기서 다시 쓰지 않는다). TLS 연결 추출은 tls_flows,
모델 k의 입력은 pcap_flows.prefix_input과 같은 정의(앞 k개, 나머지 0, 30칸)다.
범위 밖 집계만 여기서 따로 센다(추출기는 TLS가 아닌 연결을 버리기 때문).
"""

import json
import struct
import time
from pathlib import Path

import joblib
import numpy as np

from src.track_b.pcap_flows import K_MAX
from src.track_b.robust_inputs import make_input
from src.track_b.staged import DECIDED, HOLD, HOLD_INPUT, LABELS, decide_tiers, decision_time
from src.track_b.tls_flows import assemble_tls_flows, iter_packets_with_prefix

PCAP_LE_US = b"\xd4\xc3\xb2\xa1"
PCAPNG = b"\x0a\x0d\x0d\x0a"


class InputError(ValueError):
    """사용자에게 그대로 보여 줄 입력 오류."""


def load_model(model_dir):
    """models.joblib(dict {k: 모델})와 metadata.json을 읽고 classes_ 순서를 확인한다."""
    model_dir = Path(model_dir)
    meta = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    models = joblib.load(model_dir / "models.joblib")
    for k, m in models.items():
        m.n_jobs = 1  # 서버 스레드에서 동시 요청 시 병렬 작업자 대기 방지(연결 수천 개는 단일 작업자로 충분)
        if tuple(m.classes_) != LABELS:
            raise ValueError(f"k={k} 모델의 classes_ {tuple(m.classes_)} != {LABELS}")
    return models, meta


def check_pcap(path):
    with open(path, "rb") as f:
        magic = f.read(4)
    if magic == PCAPNG:
        raise InputError("pcapng")
    if magic != PCAP_LE_US:
        raise InputError("format")


def predict_proba(models, flows, K, k_start, progress=None):
    """(연결 수, K, 4) LABELS 순서. 열 j = k=j+1개 입력. k_start 전과 K 사이 미사용 칸은 0(판정이 보지 않음)."""
    seq = np.zeros((len(flows), K_MAX))
    for i, f in enumerate(flows):
        seq[i, :len(f.seq)] = f.seq
    proba = np.zeros((len(flows), K, len(LABELS)))
    if not flows:
        return proba
    for k in range(k_start, K + 1):
        proba[:, k - 1] = models[k].predict_proba(make_input(seq, k, "base"))
        if progress:
            progress("judge", done=k - k_start + 1, total=K - k_start + 1)
    return proba


def _ip_tuples(path):
    """범위 밖 집계용: (ts, proto, a, b, payload 앞 6바이트) — IPv4 TCP/UDP, 그 밖은 proto 이름만."""
    with open(path, "rb") as f:
        data = f.read()
    pos = 24
    while pos + 16 <= len(data):
        ts_s, ts_u, incl = struct.unpack_from("<III", data, pos)
        ts = ts_s + ts_u / 1e6
        start, pos = pos + 16, pos + 16 + incl
        if pos > len(data) or incl < 14:
            break
        etype, off = struct.unpack_from(">H", data, start + 12)[0], 14
        if etype == 0x8100 and incl >= 18:
            etype, off = struct.unpack_from(">H", data, start + 16)[0], 18
        if etype == 0x86DD:
            yield ts, "IPv6", None, None, b""
            continue
        if etype != 0x0800 or incl < off + 20:
            continue
        ip = start + off
        proto, ihl = data[ip + 9], (data[ip] & 0x0F) * 4
        total = struct.unpack_from(">H", data, ip + 2)[0]
        src, dst = data[ip + 12:ip + 16], data[ip + 16:ip + 20]
        l4 = ip + ihl
        if proto == 6 and incl >= off + ihl + 20:
            sport, dport = struct.unpack_from(">HH", data, l4)
            hdr = (data[l4 + 12] >> 4) * 4
            body, plen = l4 + hdr, total - ihl - hdr
        elif proto == 17 and incl >= off + ihl + 8:
            sport, dport = struct.unpack_from(">HH", data, l4)
            body, plen = l4 + 8, total - ihl - 8
        else:
            yield ts, "기타 IP", None, None, b""
            continue
        prefix = data[body:min(body + 6, body + max(plen, 0), start + incl)]
        yield ts, ("TCP" if proto == 6 else "UDP"), (_ip(src), sport), (_ip(dst), dport), prefix


def _ip(raw):
    return ".".join(map(str, raw))


def guess_protocol(proto, ports, prefix):
    """첫 payload와 포트로 프로토콜을 추정한다(학습 아님). TLS 레코드면 None(중간부터 잡힌 TLS → 보류)."""
    if proto != "TCP" and proto != "UDP":
        return proto
    if proto == "TCP":
        if not prefix:
            return "TCP(데이터 없음)"
        if len(prefix) >= 2 and prefix[0] in (0x16, 0x17) and prefix[1] == 0x03:
            return None
        if prefix.startswith(b"SSH-"):
            return "SSH"
        return "기타 TCP(평문 등)"
    if 443 in ports and prefix and prefix[0] & 0x40:
        return "QUIC"
    if 53 in ports:
        return "DNS"
    return "기타 UDP"


def outside_connections(path, tls_keys):
    """TLS 경로로 가지 않은 연결. 반환: (범위 밖 목록, 중간부터 잡힌 TLS 보류 목록, 캡처 범위 {first, last, packets}).
    ponytail: 연결 = 정렬된 (proto, 양 끝점) 키 하나(유휴 분할 없음). 같은 4-튜플 재사용이 많으면 tls_flows처럼 분할."""
    conns, span = {}, dict(first=None, last=None, packets=0)
    for ts, proto, a, b, prefix in _ip_tuples(path):
        span["packets"] += 1
        span["first"] = ts if span["first"] is None else min(span["first"], ts)
        span["last"] = ts if span["last"] is None else max(span["last"], ts)
        key = (proto, *sorted([a, b])) if a else (proto,)  # IPv6·기타 IP는 연결을 나누지 않고 한 줄로
        c = conns.setdefault(key, dict(proto=proto, client=a, server=b, packets=0, prefix=b""))
        c["packets"] += 1
        if prefix and not c["prefix"]:
            c["prefix"] = prefix
    out, midstream_tls = [], []
    for key, c in conns.items():
        if c["proto"] == "TCP" and key[1:] in tls_keys:
            continue
        ports = (c["client"][1], c["server"][1]) if c["client"] else ()
        name = guess_protocol(c["proto"], ports, c["prefix"])
        row = dict(client=_ep(c["client"]), server=_ep(c["server"]), packets=c["packets"])
        if name is None:
            midstream_tls.append(row)
        else:
            out.append(dict(row, protocol=name))
    return out, midstream_tls, span


def _ep(ep):
    return f"{ep[0]}:{ep[1]}" if ep else ""


def analyze(path, models, meta, progress=None):
    """pcap → 화면용 dict. 판정 문턱은 metadata에서만 읽는다.
    progress(step, **detail)가 있으면 단계마다 부른다: read → flows(n) → judge(done/total) → outside → (반환)."""
    t0 = time.perf_counter()
    step = progress or (lambda *a, **k: None)
    check_pcap(path)
    K, k_start = int(meta["K"]), int(meta["k_start"])
    step("read")
    flows = assemble_tls_flows(iter_packets_with_prefix(path))
    step("flows", n=len(flows))
    proba = predict_proba(models, flows, K, k_start, step)
    payload = np.array([f.payload_packets for f in flows], dtype=int)
    end_s = np.array([f.end_s for f in flows], dtype=float)
    midstream = np.array([f.midstream for f in flows], dtype=bool)
    dec = decide_tiers(proba, payload, ~np.isnan(end_s), midstream, meta["tau_attack"], meta["tau_suspect"],
                       meta["tau_benign"], k_start=k_start)
    times = np.full((len(flows), K), np.nan)
    for i, f in enumerate(flows):
        t = f.times[:K]
        times[i, :len(t)] = t
    # decision_time은 decide 계열 상태(DECIDED/보류)를 받는다: 보류만 시각 없음
    when = decision_time(dec.assign(status=np.where(dec.status == HOLD, HOLD_INPUT, DECIDED)), times, end_s) if flows else []

    conns = []
    for i, f in enumerate(flows):
        r = dec.iloc[i]
        status = r.status
        checked = [k for k in range(k_start, K + 1) if k <= payload[i]] if not midstream[i] else []
        if bool(r.padded) or (not midstream[i] and payload[i] < K and not np.isnan(end_s[i])):
            checked = checked + ([K] if K not in checked else [])
        conns.append(dict(
            id=i, client=f"{f.client_ip}:{f.client_port}", server=f"{f.server_ip}:{f.server_port}",
            start=round(f.start_ts, 6), duration=round(f.last_ts - f.start_ts, 3), payload_packets=int(payload[i]),
            status=status, type=r.predicted if status in ("attack", "suspect") else "",
            reason=("midstream" if midstream[i] else r.reason) if status == HOLD else "",
            decided_k=int(r.stage_k) if status != HOLD else None,
            decided_s=None if status == HOLD or np.isnan(when[i]) else round(float(when[i]), 3),
            padded=bool(r.padded),
            seq=[int(v) for v in f.seq[:K]],  # 모델이 본 데이터 패킷 길이(부호 = 방향, + 클라이언트→서버)
            checks=[dict(k=k, padded=bool(k == K and payload[i] < K),
                         p={c: round(float(proba[i, k - 1, j]), 3) for j, c in enumerate(LABELS)}) for k in checked],
        ))
    step("outside")
    tls_keys = {tuple(sorted([(f.client_ip, f.client_port), (f.server_ip, f.server_port)])) for f in flows}
    outside, midstream_tls, capture = outside_connections(path, tls_keys)
    for j, row in enumerate(midstream_tls):
        conns.append(dict(row, id=len(flows) + j, status=HOLD, reason="midstream", type="", decided_k=None,
                          decided_s=None, padded=False, checks=[], seq=[], payload_packets=None, start=None, duration=None))
    return dict(connections=conns, outside=outside, capture=capture, processing_s=round(time.perf_counter() - t0, 3))
