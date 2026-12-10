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
_ATTACK_IDX = [LABELS.index(c) for c in ATTACK_LABELS]
_BENIGN_IDX = LABELS.index("benign")


def decide_continuous(proba, payload_packets, ended, midstream, tau, k_start=1, tau_benign=None):
    """연속 판정(prereg §1). proba: (n, K, 4) LABELS 순서, 열 j는 k=j+1개 입력의 확률(K=20이 기본, 마지막 열이 마지막 확인).

    - 공격 경보: 실제 입력인 시점(k <= payload)에서 공격 세 클래스 중 최대 확률 >= τ이면 즉시 경보, 그 클래스를 유형으로 고정.
    - 정상 확정: 마지막 확인(k=K, payload >= K)에서만, 앞서 경보가 없고 정상 확률 >= τ.
    - 마지막 확인에서도 둘 다 미충족이면 확신 부족 보류.
    반환 열은 decide와 같다: status, stage_k, predicted, confidence, padded.
    """
    proba = np.asarray(proba, dtype=float)
    payload, ended, midstream = np.asarray(payload_packets), np.asarray(ended, bool), np.asarray(midstream, bool)
    n, K, _ = proba.shape
    attack = proba[:, :, _ATTACK_IDX]
    amax, aarg = attack.max(axis=2), attack.argmax(axis=2)
    ks = np.arange(1, K + 1)[None, :]
    valid = (ks <= payload[:, None]) & (ks >= k_start)        # 실제 입력인 시점(k_start 이전은 경보 확인 안 함, prereg 대체 규칙 k=4..20)
    padded_last = (payload < K) & ended & ~midstream           # 종료 근거가 있는 짧은 연결: 마지막 확인만 0패딩 입력
    valid[:, K - 1] |= padded_last
    valid[midstream] = False                                   # midstream은 점수를 내지 않는다
    hit = valid & (amax >= tau - EPS)
    any_hit, first = hit.any(axis=1), hit.argmax(axis=1)
    rows = np.arange(n)
    benign_last = proba[:, K - 1, _BENIGN_IDX]
    last_ok = ~midstream & ((payload >= K) | padded_last)

    status = np.full(n, HOLD_INPUT, dtype=object)
    stage_k = np.clip(payload, 1, K)
    stage_k[midstream] = 1
    predicted = np.full(n, "", dtype=object)
    confidence = np.full(n, np.nan)
    attack_labels = np.array(LABELS, dtype=object)[_ATTACK_IDX]
    status[any_hit], stage_k[any_hit] = DECIDED, first[any_hit] + 1
    predicted[any_hit] = attack_labels[aarg[rows, first]][any_hit]
    confidence[any_hit] = amax[rows, first][any_hit]
    tau_b = tau if tau_benign is None else tau_benign  # 탐색 곡선용: 정상 확정 문턱만 따로(본 평가는 공통 τ)
    benign = ~any_hit & last_ok & (benign_last >= tau_b - EPS)
    status[benign], predicted[benign], confidence[benign] = DECIDED, "benign", benign_last[benign]
    hold = ~any_hit & last_ok & ~benign
    status[hold], confidence[hold] = HOLD_CONF, np.maximum(amax[:, K - 1], benign_last)[hold]
    stage_k[(benign | hold)] = K
    padded = padded_last & (stage_k == K) & (status != HOLD_INPUT)  # 패딩한 마지막 확인에서 난 판정
    return pd.DataFrame(dict(status=status, stage_k=stage_k, predicted=predicted, confidence=confidence, padded=padded))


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


ATTACK, SUSPECT, NORMAL, HOLD = "attack", "suspect", "normal", "hold"


def decide_tiers(proba, payload_packets, ended, midstream, tau_attack, tau_suspect, tau_benign, k_start=1):
    """[탐색적] 4단계 판정: 공격 / 의심 / 정상 / 보류. decide_continuous를 공격 문턱·의심 문턱으로 두 번 돌려 합친다.
    - 공격: 어느 시점이든 공격 클래스 확률 >= tau_attack. 의심: 공격은 아니지만 >= tau_suspect인 시점이 있음(첫 시점의 클래스·시각).
    - 정상: 공격·의심이 없고 마지막 확인에서 정상 확률 >= tau_benign. 보류: 나머지(확신 부족과 입력 부족을 합침).
    - 도달한 가장 높은 단계가 이긴다(공격 > 의심 > 정상). 보류의 원인은 reason('confidence' | 'input')에 남긴다.
    반환 열: status, reason, stage_k, predicted, confidence, padded."""
    a = decide_continuous(proba, payload_packets, ended, midstream, tau=tau_attack, k_start=k_start, tau_benign=tau_benign)
    s = decide_continuous(proba, payload_packets, ended, midstream, tau=tau_suspect, k_start=k_start, tau_benign=tau_benign)

    def is_alert(d):
        return ((d.status == DECIDED) & (d.predicted != "") & (d.predicted != "benign")).to_numpy()

    att, sus = is_alert(a), is_alert(s) & ~is_alert(a)
    out = a.copy()                                   # 정상·보류는 공격 문턱 결과를 따른다(의심이 없을 때만 그대로 쓰임)
    out.loc[sus] = s[sus]
    status = np.where(att, ATTACK, np.where(sus, SUSPECT, np.where(a.status == DECIDED, NORMAL, HOLD))).astype(object)
    reason = np.where(status == HOLD, np.where(a.status == HOLD_INPUT, "input", "confidence"), "").astype(object)
    out.insert(0, "reason", reason)
    out["status"] = status
    return out


HELPED, WORSE, UNDETERMINED, NO_DIFF = "helped", "worse", "undetermined", "no_difference"
MIN_COMMON = 30  # prereg §1: 시드별 공통 탐지·정상 최소 표본


def judge_capture(per_seed):
    """새 pcap 캡처 하나의 사전 판정(prereg §1 '새 pcap 평가의 사전 판정'). per_seed: 시드별 dict(common, benign_n, attack_n, det_cont,
    det_fixed, type_cont, type_fixed, fp_cont, fp_fixed, median_diff, cum_cont(5·10·20 지점 누적 탐지 건수), cum_fixed).
    순서: 재현율 하락 > 1%p(탐지 또는 유형 기준, 정수 비교)면 표본 수와 무관하게 안 됨 → 표본 부족이면 판단 불가 →
    누적 오탐이 기준선 초과면 안 됨 → 시각 차 중앙값 < 0(모든 시드)과 5·10·20 지점 누적 탐지가 고정 k=10 이상이면 도움 됨 → 그 외 차이 없음."""
    if any((r["det_fixed"] - r["det_cont"]) * 100 > r["attack_n"] or (r["type_fixed"] - r["type_cont"]) * 100 > r["attack_n"] for r in per_seed):
        return WORSE
    if any(r["common"] < MIN_COMMON or r["benign_n"] < MIN_COMMON for r in per_seed):
        return UNDETERMINED
    if any(r["fp_cont"] > r["fp_fixed"] for r in per_seed):
        return WORSE
    if all(r["median_diff"] < 0 and all(c >= f for c, f in zip(r["cum_cont"], r["cum_fixed"])) for r in per_seed):
        return HELPED
    return NO_DIFF


def overall_judgment(captures):
    """캡처 판정을 종합: 한 캡처 이상 도움 됨이고 안 됨이 없을 때만 helped, 모두 판단 불가면 undetermined, 그 외 not_helpful."""
    if HELPED in captures and WORSE not in captures:
        return "helped"
    if all(c == UNDETERMINED for c in captures):
        return "undetermined"
    return "not_helpful"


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
