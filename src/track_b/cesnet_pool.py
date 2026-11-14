"""[탐색적, prereg §15 예정] CESNET HTTPS brute-force flow를 HIKARI 입력 형식으로 바꾸는 함수들.

CESNET flows.csv의 PPI 열은 `[a|b|c]` 문자열이고 방향은 +1(클라이언트→서버)/−1, 길이는 양수, payload 0 패킷은 이미 제외되어 있다.
입력은 방향 부호 × 길이의 앞 30개(seq)이며, burst는 같은 방향으로 이어진 값을 합쳐 세그먼트 크기(MSS) 차이를 지운다.
"""

import numpy as np
import pandas as pd

N = 30
BURST_CAP = 8000
TEST_APPS = {"mediawiki", "grafana", "joomla", "redmine"}
TEST_CAPTURES = {"backbone_capture_6", "backbone_capture_7"}


def parse_ppi(text):
    """`[1|-1|1]` → [1, -1, 1]. 비었거나 결측이면 []."""
    if not isinstance(text, str):
        return []
    body = text.strip().strip("[]")
    return [int(v) for v in body.split("|")] if body else []


def to_seq(directions, lengths, n=N):
    """방향 부호 × 길이의 앞 n개를 0으로 채운 길이 n 배열로."""
    out = np.zeros(n, dtype=int)
    for i, (d, length) in enumerate(zip(directions[:n], lengths[:n])):
        out[i] = d * length
    return out


def burst(seq, k, cap=BURST_CAP):
    """(n, 30) 방향 부호 길이에서 앞 k개 안의 같은 방향 연속 값을 합치고 크기를 cap으로 자른다(부호 유지). 30칸 0 채움."""
    x = np.asarray(seq)
    out = np.zeros_like(x)
    for r, row in enumerate(x):
        runs = []
        for v in row[:k]:
            if v == 0:
                break
            if runs and (runs[-1] > 0) == (v > 0):
                runs[-1] += v
            else:
                runs.append(int(v))
        runs = [int(np.sign(v)) * min(abs(v), cap) for v in runs]
        out[r, :len(runs)] = runs
    return out


def keep_row(directions, lengths):
    """연결의 시작이 보이고 양방향인 행만: 첫 payload가 +1이고 100바이트 이상, +1과 −1이 모두 있음(타임아웃으로 쪼개진 이어진 행 제거)."""
    return bool(directions) and directions[0] == 1 and lengths[0] >= 100 and (1 in directions) and (-1 in directions)


def split_of(scenario):
    """공격은 앱 단위(시험 앱 mediawiki·grafana·joomla·redmine), 정상은 캡처 단위(시험 backbone_capture_6·7)."""
    if scenario.startswith("backbone_capture_"):
        return "test" if scenario in TEST_CAPTURES else "train"
    return "test" if scenario.rsplit("_", 1)[0] in TEST_APPS else "train"


def sample_rows(df, attack_cap=300, benign_cap=2000, seed=0):
    """시나리오(공격) 또는 캡처(정상)마다 최대 cap행을 시드 고정으로 뽑는다. 원래 순서를 유지한다."""
    parts = []
    for scenario, g in df.groupby("SCENARIO", sort=False):
        cap = attack_cap if (g.CLASS == 1).all() else benign_cap
        parts.append(g if len(g) <= cap else g.sample(n=cap, random_state=seed).sort_index())
    return pd.concat(parts)
