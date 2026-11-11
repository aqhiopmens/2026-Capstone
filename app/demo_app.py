"""시연 대시보드(Streamlit): 저장된 pcap 분석 · 판정 시점 표시. 실행: streamlit run app/demo_app.py (DATA_DIR 환경변수 필요).

모델은 4클래스 RF(원본 seq, k=10, 시드 0). 첫 화면에 성과와 한계를 같은 크기의 카드로 나란히 보이고, 탭은 자료·모델 / 연결 목록·상세 / 평가 요약.
판정(모델의 출력)과 결과(정답 대조)는 색을 따로 쓴다: 결과가 있으면 결과만 빨강/초록으로 강조하고 판정은 중립색으로 둔다.
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.common.config import DATA_DIR
from src.track_b.demo_infer import SCORABLE, analyze_pcap, file_sha256, match_to_original, score_connections
from src.track_b.demo_model import K, V2, load_model
from src.track_b.four_class import CLASSES

ROOT = Path(__file__).resolve().parents[1]
STATUS_KR = {"reached_k": "앞 10개 패킷을 모두 관측해 판정", "short_closed_padded": "패킷이 10개 미만 — 연결 종료를 확인한 뒤 판정",
             "short_unconfirmed": "패킷이 10개 미만이고 종료를 확인하지 못함 — 판정 보류", "short_late_payload_excluded": "종료 확인 뒤에도 데이터가 이어져 채점 제외",
             "midstream_excluded": "연결 시작을 관측하지 못해 채점 제외"}
SOURCE_KR = {"https_0416": "HTTPS 04-16 (알려진 피해자 .242.104 + 정상)", "https_0416_new_victim": "HTTPS 04-16 새 피해자 .88.81 (한계 사례)", "xml_0417": "XML 04-17",
             "probing_test": "Probing 시험 구간"}
NAME_KR = {"benign": "정상", "probing": "Probing", "bruteforce_xml": "Bruteforce-XML", "bruteforce_https": "Bruteforce-HTTPS"}
VERDICT_STYLE = {"공격으로 판정": "background-color:#fdeceb;color:#b3260e;font-weight:600", "정상으로 판정": "background-color:#eaf6e5;color:#1d6b02",
                 "판정 보류": "background-color:#eceff1;color:#3b434b"}
RESULT_STYLE = {"놓친 공격": "background-color:#fdeceb;color:#b3260e;font-weight:600", "오탐": "background-color:#fdeceb;color:#b3260e;font-weight:600",
                "잡아낸 공격": "background-color:#eaf6e5;color:#1d6b02;font-weight:600", "맞힘": "background-color:#eaf6e5;color:#1d6b02"}

CSS = """<style>
.block-container{padding-top:2.4rem;max-width:1400px}
h1{font-size:1.55rem !important;font-weight:700 !important;letter-spacing:-0.01em}
h2{font-size:1.1rem !important;font-weight:700 !important}
[data-testid="stVerticalBlockBorderWrapper"]{background:#fff;border-radius:8px;border-color:#d5dbdb}
.kpi-label{font-size:.85rem;color:#545b64;font-weight:600}
.kpi-value{font-size:2rem;font-weight:700;line-height:1.3;font-variant-numeric:tabular-nums}
.kpi-value.ok{color:#1d6b02}.kpi-value.bad{color:#b3260e}
.kpi-sub{font-size:.82rem;color:#545b64}
.pill{display:inline-block;padding:1px 9px;border-radius:10px;font-size:.78rem;font-weight:600;margin-left:6px}
.pill.ok{background:#eaf6e5;color:#1d6b02}.pill.bad{background:#fdeceb;color:#b3260e}.pill.neutral{background:#eceff1;color:#3b434b}
.detail-title{font-weight:700;font-size:1rem;margin-bottom:.4rem}
.miss-line{color:#b3260e;font-weight:600}
button[role="tab"]{padding:10px 20px !important}
</style>"""

st.set_page_config(page_title="저장된 pcap 분석 · 판정 시점 표시", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
st.title("저장된 pcap 분석 · 판정 시점 표시")
st.caption("저장된 pcap을 분석한 결과이며 **실시간 운영 결과가 아닙니다.** 연결마다 **앞 10개 패킷만** 보고 정상/공격 유형을 판정합니다. **학습에 없던 공격 유형·새 피해자는 탐지를 보증하지 않습니다.**")


@st.cache_resource
def get_model(model_dir):
    return load_model(model_dir)


@st.cache_data(show_spinner="pcap 분석 중…")
def analyze(path, sha, model_dir, with_labels):
    model, _ = get_model(model_dir)
    conn, timing = analyze_pcap(path, model)
    if with_labels:
        conn = match_to_original(conn, pd.read_csv(path + ".match.csv", keep_default_na=False), sha)
    return conn, timing


def kpi(col, label, value, sub="", tone="neutral", pill=None):
    badge = f'<span class="pill {tone}">{pill}</span>' if pill else ""
    with col.container(border=True):
        st.markdown(f'<div class="kpi-label">{label}</div><div class="kpi-value {tone}">{value}</div><div class="kpi-sub">{sub}{badge}</div>', unsafe_allow_html=True)


demo_dir, model_root = DATA_DIR / "demo_pcaps", DATA_DIR / "models"
has_inputs = lambda p: Path(str(p) + ".match.csv").exists() and "orig_seq_9" in pd.read_csv(str(p) + ".match.csv", nrows=0).columns  # 입력 일치 검사가 가능한 대응표만
pcaps = sorted(p.stem for p in demo_dir.glob("*.pcap") if has_inputs(p)) if demo_dir.exists() else []
models = sorted(p.name for p in model_root.glob("track_b_demo_*")) if model_root.exists() else []

with st.sidebar:
    st.header("분석할 자료")
    model_name = st.selectbox("모델", models) if models else None
    source = st.radio("자료", ["시연 pcap(정답 대응표 있음)", "다른 pcap 올리기(정답 없음)"])
    path, with_labels = None, False
    if source.startswith("시연") and pcaps:
        choice = st.selectbox("시연 pcap", pcaps, index=next((i for i, n in enumerate(pcaps) if n.endswith("_64")), 0))
        path, with_labels = str(demo_dir / f"{choice}.pcap"), True
    elif source.startswith("다른"):
        up = st.file_uploader("classic libpcap(.pcap)", type=["pcap"])
        if up:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pcap") as tmp:
                tmp.write(up.getvalue())
            path = tmp.name

if not (path and model_name):
    st.info("왼쪽에서 모델과 pcap을 고르세요.")
    st.stop()

sha = file_sha256(path)
conn, timing = analyze(path, sha, str(model_root / model_name), with_labels)
if conn.empty:
    st.info("분석할 연결이 없습니다(데이터가 오간 443 연결 0개).")
    st.stop()

judged = conn.status.isin(SCORABLE)
conn = conn.assign(verdict=np.select([judged & (conn.predicted != "benign"), judged], ["공격으로 판정", "정상으로 판정"], "판정 보류"))
scored_mask = judged & (conn.match == "matched") & conn.input_match if with_labels else pd.Series(False, index=conn.index)
conn["scoring"] = np.where(scored_mask, "채점", np.where(judged, "채점 제외", "-"))
if with_labels:
    attack_row = conn.actual != "benign"
    conn["result"] = np.select([scored_mask & ~attack_row & (conn.predicted == "benign"), scored_mask & ~attack_row,
                                scored_mask & attack_row & (conn.predicted != "benign"), scored_mask & attack_row, judged], ["맞힘", "오탐", "잡아낸 공격", "놓친 공격", "채점 제외"], "-")

# 첫 화면: 성과와 한계를 같은 크기의 카드로 나란히
if with_labels:
    sc = score_connections(conn)
    scored = conn[scored_mask]
    attack = scored[scored.actual != "benign"]
    fp, nb = sc["benign_false_alarms"], sc["benign_scored"]
    known, new = attack[attack.source == "https_0416"], attack[attack.source == "https_0416_new_victim"]
    hit = lambda d: int((d.predicted != "benign").sum())
    cards = st.columns(4)
    kpi(cards[0], "분석 연결", f"{len(conn):,}개", f"채점 {sc['scored']:,}개 · 채점 제외 {len(conn) - sc['scored']:,}개")
    kpi(cards[1], "정상 오탐", f"{fp}/{nb}건", "정상을 공격으로 잘못 판정", "ok" if fp == 0 else "bad", "오탐 없음" if fp == 0 else "오탐 있음")
    if len(new):
        kpi(cards[2], "알려진 피해자 공격 탐지", f"{hit(known)}/{len(known)}건", "학습에 있던 피해자", "ok" if hit(known) == len(known) else "neutral", "탐지" if hit(known) else None)
        kpi(cards[3], "새 피해자 공격 탐지", f"{hit(new)}/{len(new)}건", "학습에 없던 피해자", "bad" if hit(new) < len(new) else "ok", "한계 사례")
        st.caption("알려진 피해자의 공격은 탐지했지만, 학습에 없던 새 피해자의 공격은 이 모델이 놓칩니다.")
    else:
        kpi(cards[2], "공격 탐지", f"{hit(attack)}/{len(attack)}건", "공격을 공격(어떤 유형이든)으로 판정", "ok" if hit(attack) == len(attack) else "neutral")
        kpi(cards[3], "놓친 공격", f"{len(attack) - hit(attack)}건", "공격을 정상으로 판정", "ok" if hit(attack) == len(attack) else "bad")
        st.caption("학습에 없던 공격 유형·새 피해자는 탐지를 보증하지 않습니다.")
else:
    cards = st.columns(4)
    kpi(cards[0], "분석 연결", f"{len(conn):,}개")
    for c, v in zip(cards[1:], ["공격으로 판정", "정상으로 판정", "판정 보류"]):
        kpi(c, v, f"{int((conn.verdict == v).sum())}개")
    st.caption("정답을 대조할 수 없는 자료라 미탐·오탐은 표시하지 않습니다.")

t1, t2, t3 = st.tabs(["자료·모델", "연결 목록·상세", "평가 요약"])
meta = load_model(model_root / model_name)[1]

with t1:
    if with_labels:
        st.write("시험 구간 pcap의 앞부분(64 MiB)을 같은 규칙으로 잘라 만든 **시연용 자료**입니다. 자르는 크기는 모델의 판정 결과를 보지 않고 정했고, "
                 "처음 만든 HTTPS 10 MiB 자료를 먼저 확인한 뒤 고정한 **시연용으로 추가 구성한 사례**입니다. 정답은 채점에만 쓰고 모델에는 주지 않습니다.")
    st.write(f"모델: 4클래스 분류기(정상·Probing·Bruteforce-XML·Bruteforce-HTTPS), 연결마다 앞 {meta['k']}개 패킷 길이만 사용, 시드 {meta['seed']}.")
    with st.expander("자세히 보기(검증 정보)"):
        st.markdown(f"모델 `{meta['run_id']}` · 원 평가 `{meta['source_eval_id']}` · 입력 원본 `seq`  \n"
                    f"확률 열 순서(`classes_`): {meta['model_classes']} / 화면 표시 순서: {meta['display_classes']}  \n"
                    f"기존 평가 예측과 대조: 키 {'일치' if meta['v2_comparison']['keys_equal'] else '불일치'}, 라벨 {meta['v2_comparison']['label_match']:,}/{meta['v2_comparison']['rows']:,}  \n"
                    f"pcap SHA `{sha[:12]}…`")

with t2:
    with st.container(border=True):
        f1c, f2c = st.columns(2)
        f_verdict = f1c.segmented_control("판정", ["모두", "공격으로 판정", "정상으로 판정", "판정 보류"], default="모두", key="f_verdict") or "모두"
        f_result = (f2c.segmented_control("채점 결과", ["모두", "잡아낸 공격", "놓친 공격", "오탐"], default="모두", key="f_result") or "모두") if with_labels else "모두"
    mask = pd.Series(True, index=conn.index)
    if f_verdict != "모두":
        mask &= conn.verdict == f_verdict
    if f_result != "모두":
        mask &= conn.result == f_result
    p_cols = [c for c in conn.columns if c.startswith("p_")]
    view = pd.DataFrame(dict(연결=conn.client_ip + ":" + conn.client_port.astype(str) + " → " + conn.server_ip, 판정=conn.verdict,
                             확률=conn[p_cols].max(axis=1), 기다린시간_초=conn.observation_wait_s, 채점=conn.scoring))
    if with_labels:
        view.insert(2, "결과", conn.result)
    view = view[mask]
    left, right = st.columns([3, 2])
    with left:
        st.caption(f"{len(view):,}개 연결 — 행을 클릭하면 오른쪽에 상세가 열립니다.")
        if view.empty:
            st.info("조건에 맞는 연결이 없습니다. 위 필터를 '모두'로 바꿔 보세요.")
        # 정답 대조가 있으면 색은 결과(맞힘/놓침)에만 쓰고 판정 칸은 중립색으로 둔다(판정 초록 + 결과 빨강의 모순 신호 방지)
        styled = view.style.map(lambda v: "background-color:#f1f3f5;color:#3b434b" if with_labels else VERDICT_STYLE.get(v, ""), subset=["판정"])
        if with_labels:
            styled = styled.map(lambda v: RESULT_STYLE.get(v, ""), subset=["결과"])
        event = st.dataframe(styled, on_select="rerun", selection_mode="single-row", hide_index=True, width="stretch", height=430, key="conn_table",
                             column_config={"확률": st.column_config.NumberColumn(format="%.2f"), "기다린시간_초": st.column_config.NumberColumn("기다린 시간(초)", format="%.2f")})
        st.caption("'기다린 시간'은 연결이 시작된 뒤 판정에 필요한 패킷이 도착하기까지 걸린 시간(패킷 시각 기준)입니다. 판정은 나왔지만 정답을 대조할 수 없는 연결은 '채점 제외'로 표시하며, 사유별 건수는 평가 요약 탭에 있습니다.")
    with right:
        rows = event.selection.rows if event and event.selection else []
        if view.empty:
            st.stop()
        r = conn.loc[view.index[rows[0] if rows else 0]]
        prob = max(r[f"p_{c}"] for c in CLASSES) if r.status in SCORABLE else None
        with st.container(border=True):
            st.markdown(f'<div class="detail-title">{r.client_ip}:{r.client_port} → {r.server_ip}</div>', unsafe_allow_html=True)
            scored_row = with_labels and r.scoring == "채점"
            verdict_tone = "neutral" if scored_row else {"공격으로 판정": "bad", "정상으로 판정": "ok"}.get(r.verdict, "neutral")
            verdict_text = r.verdict if prob is None else f"{NAME_KR[r.predicted]}로 판정 · 확신 {prob:.0%}"
            result_html = ""
            if scored_row:
                good = r.result in ("맞힘", "잡아낸 공격")
                result_html = f'<span class="pill {"ok" if good else "bad"}">{r.result}</span>'
            st.markdown(f'<span class="pill {verdict_tone}" style="margin-left:0">{verdict_text}</span>{result_html}', unsafe_allow_html=True)
            if scored_row and r.result in ("놓친 공격", "오탐"):
                st.markdown(f'<div class="miss-line">정답은 {NAME_KR[r.actual]}입니다. 확신 {prob:.0%}로 판정했지만 {"놓쳤습니다" if r.result == "놓친 공격" else "오탐입니다"}.</div>', unsafe_allow_html=True)
            elif scored_row:
                st.write(f"정답은 {NAME_KR[r.actual]}입니다.")
            w = r.observation_wait_s
            if r.verdict == "판정 보류":
                st.write(f"{STATUS_KR[r.status]}.")
            elif r.status == "reached_k":
                st.caption(f"연결이 시작된 지 **{w:.2f}초** 만에 앞 10개 패킷을 모아 판정했습니다.")
            else:
                st.caption(f"패킷이 10개에 못 미치는 짧은 연결이라, 연결이 끝난 것을 확인한 **{w:.2f}초** 시점에 판정했습니다.")
            lens = [r[f"len_{j}"] for j in range(K)]
            st.bar_chart(pd.DataFrame({"클라이언트→서버": [max(v, 0) for v in lens], "서버→클라이언트": [max(-v, 0) for v in lens]}, index=range(1, K + 1)),
                         color=["#0972d3", "#8a5a00"], height=220, x_label="패킷 순번(앞 10개)", y_label="길이(바이트)")
            with st.expander("자세히 보기(기술 정보)"):
                st.write(f"상태: {STATUS_KR[r.status]} · 데이터가 오간 패킷 수 {int(r.payload_packets)}개")
                if prob is not None:
                    st.dataframe(pd.DataFrame({"클래스": [NAME_KR[c] for c in CLASSES], "확률": [float(r[f'p_{c}']) for c in CLASSES]}), hide_index=True,
                                 column_config={"확률": st.column_config.ProgressColumn("확률", min_value=0.0, max_value=1.0, format="%.3f")})

with t3:
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.header("이 자료의 채점 결과(시드 0)")
            if with_labels:
                s = score_connections(conn)
                st.write(f"전체 연결 {s['total']}개(분모: 데이터가 오간 연결) · 정답 확인 {s['matched']}개 · **실제 채점 {s['scored']}개**")
                reasons = pd.DataFrame([
                    ("연결 시작을 관측하지 못한 연결", s["excluded_midstream"]),
                    ("종료를 확인하지 못한 짧은 연결", s["excluded_short_unconfirmed"]), ("종료 확인 뒤에도 데이터가 이어진 짧은 연결", s["excluded_late_payload"]),
                    ("그 밖에 정답 확인 불가", s["unmatched"] - s["excluded_midstream_unmatched"]), ("정답 후보가 여러 개", s["ambiguous"]), ("입력 불일치", s["excluded_input_mismatch"])],
                    columns=["채점 제외 사유", "연결 수"])
                st.dataframe(reasons, hide_index=True, width="stretch")
                if s["excluded_midstream_unmatched"]:
                    st.caption(f"연결 시작을 관측하지 못한 연결 중 {s['excluded_midstream_unmatched']}개는 정답 대응표에 없어 확인하지 못했고, 합계에 중복 계산하지 않았습니다.")
                st.write(f"앞 10개 패킷에 못 미친 연결 {s['short_total']}개({s['short_ratio']:.1%}) 중 종료 확인 후 판정 {s['short_closed_padded']}개 · 정상 오탐 {s['benign_false_alarms']} / 정상 채점 {s['benign_scored']}")
                cm = s["confusion"].rename(index=NAME_KR, columns=NAME_KR)
                cm.index.name, cm.columns.name = "실제", "예측"
                st.dataframe(cm.style.map(lambda v: "font-weight:700;background-color:#e6f0fa" if v > 0 else "color:#9aa3ad"), width="stretch")
                if "source" in conn:
                    ok = conn[scored_mask]
                    by = ok.assign(맞힘=ok.predicted == ok.actual).groupby(["source", "actual"]).agg(채점=("맞힘", "size"), 맞힘=("맞힘", "sum")).reset_index()
                    by["재현율"] = by.맞힘 / by.채점
                    by["그룹"] = by.source.map(SOURCE_KR).fillna(by.source)
                    st.caption("그룹별 채점(HTTPS는 피해자별). 새 피해자 .88.81은 학습에 없던 한계 사례입니다.")
                    st.dataframe(by[["그룹", "actual", "채점", "맞힘", "재현율"]].rename(columns={"actual": "실제"}).assign(실제=lambda d: d.실제.map(NAME_KR)), hide_index=True,
                                 column_config={"재현율": st.column_config.NumberColumn(format="%.3f")})
                st.caption("이 시연 자료의 결과이며 연구 전체 성능이 아닙니다.")
            else:
                st.info("정답 대응표가 없는 pcap이라 채점하지 않습니다.")
    with right:
        with st.container(border=True):
            st.header("기존 평가 요약")
            st.caption(f"평가 ID {V2} · 전체 시험 3시드 평균")
            f = ROOT / "outputs/results" / f"track_b_four_class_{V2}" / "summary.csv"
            if f.exists():
                row = pd.read_csv(f).query("kind == 'seq' and k == 10 and model == 'rf'").iloc[0]
                st.metric("macro-F1(전체 시험)", f"{row.macro_f1:.4f}")
                st.dataframe(pd.DataFrame({"클래스": [NAME_KR[c] for c in CLASSES], "재현율(3시드 평균)": [float(row[f"recall_{c}"]) for c in CLASSES]}), hide_index=True,
                             column_config={"재현율(3시드 평균)": st.column_config.NumberColumn(format="%.3f")})
                st.caption("새 피해자 .88.81 공격은 전부 정상으로 판정돼(재현율 0) 전체 값이 낮고, 이를 뺀 4클래스는 0.999 이상이나 각 유형이 서로 다른 도구·서버·캡처에서 나와 쉬운 구분입니다. 시연 모델은 시드 0 하나이며 이 표는 3시드 평균입니다.")
            else:
                st.info("평가 요약 파일이 이 브랜치에 없습니다.")
    with st.container(border=True):
        st.header("처리시간 vs 관측 대기시간(별도)")
        reached, padded = conn[conn.status == "reached_k"].observation_wait_s, conn[conn.status == "short_closed_padded"].observation_wait_s
        st.write(f"프로그램 처리시간(계산에 걸린 시간): 파일 읽기·연결 조립 {timing['parse_and_assemble_s']:.3f}s · 특징 만들기 {timing['features_s']:.3f}s · 예측 {timing['predict_s']:.3f}s "
                 f"(합 {timing['total_s']:.3f}s, 연결 {timing['connections']:,}개, 이 노트북 측정)  \n"
                 f"관측 대기시간(패킷이 도착하기를 기다린 시간, 패킷 시각 기준): 앞 10개 패킷을 모두 관측한 연결은 중앙값 {reached.median():.3f}s · 90% {reached.quantile(0.9):.3f}s"
                 f" / 10개에 못 미쳐 종료 확인 후 판정한 연결은 연결 시작~종료 확인까지 중앙값 {padded.median():.3f}s")
