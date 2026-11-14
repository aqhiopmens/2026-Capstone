"""HIKARI 단계적 판정 (사전 고정: docs/track_b_staged_prereg.md §1).

확률 열 순서는 어디서나 sklearn classes_ 사전순(LABELS)이다. 표시 순서(four_class.CLASSES)는 보고 표를 만들 때만 쓴다.
"""

import numpy as np
import pandas as pd

from src.track_b.four_class import CLASSES

LABELS = tuple(sorted(CLASSES))
DECIDED, HOLD_INPUT, HOLD_CONF = "decided", "hold_input", "hold_confidence"
EPS = 1e-9  # 확률 >= τ 비교의 부동소수 허용


def fit_proba(seed, x_train, y_train, x_test):
    """RF(공유 기준선 설정, workers=2)를 학습하고 클래스 확률 (n, 4)를 LABELS 순서로 돌려준다.
    열 매핑은 여기 한 곳에서만 확인한다. 학습에 없는 클래스가 있으면 열이 밀리므로 오류로 멈춘다."""
    from src.common.models import make_model

    model = make_model("rf", seed=seed, workers=2).fit(x_train, y_train)
    if tuple(model.classes_) != LABELS:
        raise ValueError(f"classes_ {tuple(model.classes_)} != LABELS {LABELS}")
    return model.predict_proba(x_test)


def decide(proba, payload_packets, ended, midstream, stages, tau):
    """연결별 단계적 판정. proba: (n, 단계 수, 4) LABELS 순서. 반환 열: status, stage_k, predicted, confidence, padded.

    - 단계 k에서 최대 확률 >= τ이면 확정(정상 확정 포함), 아니면 다음 단계.
    - payload < k이고 종료 근거(ended)가 있으면 0패딩으로 그 단계를 판정하며 그 단계가 마지막이다(padded).
    - payload < k이고 종료 근거가 없거나 midstream이면 입력 부족 보류(확신 부족과 따로).
    - 마지막(또는 padded) 단계에서도 τ 미만이면 확신 부족 보류.
    """
    proba = np.asarray(proba, dtype=float)
    payload, ended, midstream = np.asarray(payload_packets), np.asarray(ended, bool), np.asarray(midstream, bool)
    n = len(proba)
    status = np.full(n, "", dtype=object)
    stage_k = np.full(n, stages[0])
    predicted = np.full(n, "", dtype=object)
    confidence = np.full(n, np.nan)
    padded = np.zeros(n, dtype=bool)
    active = ~midstream
    status[midstream] = HOLD_INPUT
    labels = np.array(LABELS, dtype=object)
    for i, k in enumerate(stages):
        full = payload >= k
        short = active & ~full & ~ended  # 입력 부족, 종료 근거 없음
        status[short], stage_k[short] = HOLD_INPUT, k
        active = active & ~short
        p = proba[:, i, :]
        conf, label = p.max(axis=1), labels[p.argmax(axis=1)]
        final = (i == len(stages) - 1) | ~full  # 마지막 단계이거나 padded 단계
        hit = active & (conf >= tau - EPS)
        miss = active & ~hit & final
        for mask, st in ((hit, DECIDED), (miss, HOLD_CONF)):
            status[mask], stage_k[mask], confidence[mask], padded[mask] = st, k, conf[mask], ~full[mask]
        predicted[hit] = label[hit]
        active = active & ~hit & ~miss
    return pd.DataFrame(dict(status=status, stage_k=stage_k, predicted=predicted, confidence=confidence, padded=padded))


ATTACK_LABELS = ("probing", "bruteforce_xml", "bruteforce_https")


def policy_metrics(dec, actual, source):
    """정책 결과를 정수 건수로 요약한다(경계 비교를 정수로 하려고 비율을 돌려주지 않는다).

    오탐 = 정상이 공격 클래스로 확정된 것(보류는 오탐 아님). 탐지 = 공격이 공격 클래스로 확정된 것(유형은 무관).
    hit_* = 유형까지 맞힌 것. 보류한 공격은 n_*(분모)에 남고 hit_*에는 들어가지 않는다.
    """
    actual, source = np.asarray(actual, dtype=object), np.asarray(source, dtype=object)
    pred, status = dec.predicted.to_numpy(dtype=object), dec.status.to_numpy(dtype=object)
    benign = actual == "benign"
    alarm = (pred != "") & (pred != "benign")
    m = dict(total=len(dec), benign_n=int(benign.sum()), fp=int((benign & alarm).sum()),
             decided=int((status == DECIDED).sum()), hold_input=int((status == HOLD_INPUT).sum()),
             hold_confidence=int((status == HOLD_CONF).sum()),
             attack_n=int((~benign).sum()), detected=int((~benign & alarm).sum()))
    groups = {c: actual == c for c in ATTACK_LABELS}
    https = actual == "bruteforce_https"  # HTTPS는 기존 피해자와 새 피해자(.88.81)를 따로 센다
    groups["https_existing"] = https & (source == "https_0416")
    groups["https_new_victim"] = https & (source == "https_0416_new_victim")
    for name, sel in groups.items():
        label = "bruteforce_https" if name.startswith("https_") else name
        m[f"n_{name}"], m[f"hit_{name}"] = int(sel.sum()), int((sel & (pred == label)).sum())
    return m


RECALL_GROUPS = ATTACK_LABELS + ("https_existing",)


def select_tau(metrics, baseline):
    """prereg §1 τ 선택: 세 시드 모두에서 세 조건을 만족하는 가장 작은 τ. 반환 (τ 또는 None, τ별 조건표).

    metrics: 행 = 시드 × τ(열: seed, tau, policy_metrics 건수). baseline: 행 = 시드(고정 k=10 건수).
    조건 ① fp <= 기준선 fp ② 공격 탐지와 유형·기존 피해자별 hit 하락 <= 1%p(정수로 (기준선-hit)*100 <= 분모) ③ decided*10 >= 기준선*9.
    시드 행이 빠진 τ는 건너뛰지 않고 탈락시킨다. 새 피해자는 보고만 하고 조건에 넣지 않는다.
    """
    base = baseline.set_index("seed")
    seeds = set(base.index)
    rows = []
    for tau, g in metrics.groupby("tau"):
        g = g.set_index("seed")
        complete = set(g.index) == seeds
        fp = recall = decided = complete
        if complete:
            for s in seeds:
                r, b = g.loc[s], base.loc[s]
                fp = fp and r.fp <= b.fp
                recall = recall and (b.detected - r.detected) * 100 <= r.attack_n and all(
                    (b[f"hit_{c}"] - r[f"hit_{c}"]) * 100 <= r[f"n_{c}"] for c in RECALL_GROUPS)
                decided = decided and r.decided * 10 >= b.decided * 9
        rows.append(dict(tau=float(tau), seeds_complete=complete, cond_fp=bool(fp), cond_recall=bool(recall),
                         cond_decided=bool(decided), passed=bool(fp and recall and decided)))
    table = pd.DataFrame(rows).sort_values("tau", ignore_index=True)
    passed = table[table.passed]
    return (float(passed.tau.min()) if len(passed) else None), table


MIN_STAGE20 = 30  # prereg §1: 20단계 유지 기준 최소 건수(시드별)


def keep_stage20(dec10, dec20, actual, payload_packets, base_fp):
    """한 시드에서 5→10→20을 5→10 대비 유지할지 판단(prereg §1 '5→10으로 줄이는 기준').
    dec10: decide(stages=(5,10)), dec20: decide(stages=(5,10,20)), 같은 τ·같은 연결.
    keep = 10단계에서 확신 부족으로 보류된 공격 중 payload>=20인 건수 >= 30
           AND 20단계가 추가로 탐지한 공격 >= 30 AND 20단계 정책의 오탐 <= 기준선(고정 k=10) 오탐.
    세 시드 모두 keep이어야 20단계를 쓴다(호출 쪽에서 all()).
    """
    actual, payload = np.asarray(actual, dtype=object), np.asarray(payload_packets)
    attack = actual != "benign"
    alarm10 = ((dec10.predicted != "") & (dec10.predicted != "benign")).to_numpy()
    alarm20 = ((dec20.predicted != "") & (dec20.predicted != "benign")).to_numpy()
    held = int((attack & (dec10.status == HOLD_CONF).to_numpy() & (payload >= 20)).sum())
    extra = int((attack & alarm20 & ~alarm10).sum())
    fp20 = int((~attack & alarm20).sum())
    return dict(reached20_held=held, extra_detect=extra, fp20=fp20,
                keep=held >= MIN_STAGE20 and extra >= MIN_STAGE20 and fp20 <= base_fp)


FIN, RST = 0x01, 0x04
SERVER_PORT = 443
TS_EPS = 1e-6  # flows.csv의 start_ts는 6자리 반올림이므로 구간 경계 허용


def pcap_packets(path):
    """pcap_flows.iter_tcp_packets의 (packet, skipped) 쌍에서 packet만 꺼낸다."""
    from src.track_b.pcap_flows import iter_tcp_packets

    return (packet for packet, _ in iter_tcp_packets(path))


def end_evidence(packets, flows):
    """연결 종료 근거 시각(연결 시작 0초 기준 초). 근거 = RST, 또는 클라이언트·서버 양방향 FIN이 모두 관측된 시점.
    FIN 한쪽뿐이거나 근거가 없으면 NaN. flows.csv의 closed(FIN/RST 하나만 봐도 참)로는 알 수 없어 패킷을 다시 읽는다.

    packets: (ts, src, sport, dst, dport, flags, seq, payload_len) 이터레이터(443 서버 포트만 본다).
    flows: client_ip, client_port, server_ip, start_ts, duration 열. 이벤트는 같은 (클라이언트, 포트, 서버) 키의
    [start_ts, start_ts+duration] 구간을 가진 플로우에 붙인다(분할 로직은 복제하지 않는다).
    """
    events = {}  # key -> [(ts, kind)] kind: rst | fin_c | fin_s
    for ts, src, sport, dst, dport, flags, _seq, _plen in packets:
        if not flags & (FIN | RST):
            continue
        if dport == SERVER_PORT:
            key, side = (src, sport, dst), "c"
        elif sport == SERVER_PORT:
            key, side = (dst, dport, src), "s"
        else:
            continue
        if flags & RST:
            events.setdefault(key, []).append((ts, "rst"))
        if flags & FIN:
            events.setdefault(key, []).append((ts, f"fin_{side}"))
    by_key, starts = {}, {}
    for i, f in enumerate(flows.itertuples(index=False)):
        by_key.setdefault((f.client_ip, int(f.client_port), f.server_ip), []).append((float(f.start_ts), float(f.duration), i))
        starts[i] = float(f.start_ts)
    first = {}  # 플로우 번호 -> {kind: 첫 관측 시각}
    for key, items in by_key.items():
        for ts, kind in sorted(events.get(key, [])):
            # 이 이벤트가 속한 플로우: 시작이 ts 이하인 것 중 가장 늦게 시작한 것, 구간 안일 때만
            owner = max((it for it in items if it[0] <= ts + TS_EPS), key=lambda it: it[0], default=None)
            if owner is None or ts > owner[0] + owner[1] + TS_EPS:
                continue
            first.setdefault(owner[2], {}).setdefault(kind, ts)
    out = np.full(len(flows), np.nan)
    for i, seen in first.items():
        times = ([seen["rst"]] if "rst" in seen else []) + ([max(seen["fin_c"], seen["fin_s"])] if {"fin_c", "fin_s"} <= seen.keys() else [])
        if times:
            out[i] = min(times) - starts[i]
    return out


def decision_time(dec, times, end_s):
    """판정 시각(연결 시작 0초 기준 초). 확정+full이면 stage_k번째 payload 패킷 도착 시각,
    확정+padded이면 종료 근거 시각(end_s), 보류는 NaN. duration·closed는 시각으로 쓰지 않는다."""
    times, end_s = np.asarray(times, dtype=float), np.asarray(end_s, dtype=float)
    decided, padded = (dec.status == DECIDED).to_numpy(), dec.padded.to_numpy(bool)
    col = dec.stage_k.to_numpy(int) - 1
    out = np.full(len(dec), np.nan)
    full = decided & ~padded
    out[full] = times[np.flatnonzero(full), col[full]]
    pad = decided & padded
    # 종료 근거 이후에도 payload가 도착한 연결이 있어(실제 데이터에서 약 0.3%) 마지막 payload 시각보다 이르면 그 시각으로 올린다
    last = np.nanmax(np.where(np.isnan(times), -np.inf, times), axis=1)
    out[pad] = np.maximum(end_s[pad], np.where(np.isfinite(last[pad]), last[pad], -np.inf))
    return out
