"""[prereg §21] 행동(연결 반복)·모양(로그 길이) 입력. 같은 pcap 안에서, 이 연결보다 먼저 처리된(시작 시각 순) 연결만 쓴다.
간격 중앙값·모양 같은 비율은 같은 쌍의 직전 연결 최대 RECENT개로 계산한다(속도 제한, 개수 ①②③은 창 전체)."""

from collections import Counter, defaultdict, deque

import numpy as np
import pandas as pd

WINDOW, SHAPE_N, RECENT = 60.0, 5, 50
SEQ = [f"seq_{i}" for i in range(30)]
W_COLS = ["pair_n", "client_n", "client_servers", "pair_gap", "pair_same_shape"]
W2_COLS = ["pair_share", "pair_gap_cv", "pair_same_shape", "pair_rank"]  # prereg §22


def log_shape(raw, k):
    """부호 × ceil(log2(|길이|+1)), 앞 k개만(나머지 0)."""
    x = np.asarray(raw)
    x = np.where(np.arange(x.shape[1])[None, :] < k, x, 0)
    return (np.sign(x) * np.ceil(np.log2(np.abs(x) + 1))).astype(int)


def window_features(df):
    """df: pcap, client_ip, server_ip, start_ts, seq_0..29. 반환: W_COLS 열(행 순서 유지)."""
    out = np.zeros((len(df), len(W_COLS) + 1))   # 마지막 열 = pair_gap_cv(§22)
    shape = log_shape(df[SEQ].to_numpy(), SHAPE_N)[:, :SHAPE_N]
    keys = [r.tobytes() for r in shape]
    starts_all, cli_all, srv_all = df.start_ts.to_numpy(), df.client_ip.to_numpy(), df.server_ip.to_numpy()
    for _, g in df.groupby("pcap", sort=False):
        pos = g.index.to_numpy()
        order = pos[np.argsort(starts_all[pos], kind="stable")]
        client_q, client_srv = defaultdict(deque), defaultdict(Counter)   # 창 안의 (시각, 서버)
        pair_q = defaultdict(deque)                                       # 창 안의 (시각, 행)
        for i in order:
            t, c, s = starts_all[i], cli_all[i], srv_all[i]
            lo = t - WINDOW
            cq, cs = client_q[c], client_srv[c]
            while cq and cq[0][0] < lo:
                _, old = cq.popleft()
                cs[old] -= 1
                if not cs[old]:
                    del cs[old]
            pq = pair_q[(c, s)]
            while pq and pq[0][0] < lo:
                pq.popleft()
            recent = list(pq)[-RECENT:]
            gaps = np.diff([p[0] for p in recent])
            out[i] = [np.log1p(len(pq)), np.log1p(len(cq)), np.log1p(len(cs)),
                      np.log1p(np.median(gaps)) if len(gaps) else -1,
                      np.mean([keys[p[1]] == keys[i] for p in recent]) if recent else -1,
                      float(np.std(gaps) / np.mean(gaps)) if len(gaps) >= 2 and np.mean(gaps) > 0 else -1]
            cq.append((t, s))
            cs[s] += 1
            pq.append((t, i))
    return pd.DataFrame(out, columns=W_COLS + ["pair_gap_cv"], index=df.index)


def w2_features(df, w):
    """§22: 규모에 기대지 않는 행동 입력. w = window_features(df) 결과(같은 index)."""
    pair, client = np.expm1(w.pair_n), np.expm1(w.client_n)
    share = np.where(client > 0, pair / np.where(client > 0, client, 1), -1)
    rank = w.pair_n.groupby(df.pcap).rank(pct=True)
    return pd.DataFrame(dict(pair_share=share, pair_gap_cv=w.pair_gap_cv, pair_same_shape=w.pair_same_shape, pair_rank=rank), index=df.index)


C_COLS = ["c_dup", "c_div", "c_share", "c_resp_cv", "c_rank"]  # prereg §26


def client_features(df, k=10):
    """§26: 같은 pcap·같은 클라이언트의 모든 연결로 계산하는 클라이언트 단위 입력(저장된 pcap 전체 기준)."""
    head = df[SEQ[:k]].to_numpy().astype(np.int64)
    vec = pd.util.hash_pandas_object(pd.DataFrame(head), index=False).to_numpy()
    resp = np.where(head < 0, -head, 0).sum(axis=1).astype(float)
    t = pd.DataFrame(dict(pcap=df.pcap.to_numpy(), cli=df.client_ip.to_numpy(), srv=df.server_ip.to_numpy(), vec=vec, resp=resp), index=df.index)
    g = t.groupby(["pcap", "cli"])
    n = g.vec.transform("size").astype(float)
    dup = t.groupby(["pcap", "cli", "vec"]).vec.transform("size") / n
    div = g.vec.transform("nunique") / n
    share = t.groupby(["pcap", "cli", "srv"]).vec.transform("size") / n
    mean, std = g.resp.transform("mean"), g.resp.transform("std", ddof=0)
    cv = np.where(n > 1, np.where(mean > 0, std / mean.where(mean > 0, 1), 0), -1)
    rank = n.groupby(t.pcap).rank(pct=True, method="max")
    return pd.DataFrame(dict(c_dup=dup, c_div=div, c_share=share, c_resp_cv=cv, c_rank=rank), index=df.index)
