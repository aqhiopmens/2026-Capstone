"""Streamlit 발표 화면. 실행: python -m streamlit run app/demo_app.py."""

from hashlib import sha256
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.common.config import DATA_DIR
from src.track_b.demo_infer import SCORABLE, analyze_pcap, file_sha256, match_to_original, score_connections
from src.track_b.demo_model import K, V2, load_model
from src.track_b.four_class import CLASSES

ROOT = Path(__file__).resolve().parents[1]
NAMES = dict(benign="정상", probing="Probing", bruteforce_xml="Bruteforce-XML", bruteforce_https="Bruteforce-HTTPS")
FILES = dict(https_0416_64="HTTPS · 04-16", xml_0417_64="XML · 04-17", probing_test_64="Probing · 시험 구간")
STATES = {
    "reached_k": "10개 패킷 관측 후 판정",
    "short_closed_padded": "10개 미만 · 종료 확인 후 판정",
    "short_unconfirmed": "10개 미만 · 종료 미확인",
    "short_late_payload_excluded": "종료 뒤 추가 데이터 관측",
    "midstream_excluded": "연결 시작을 관측하지 못함",
}
VERDICTS = ("정상으로 판정", "공격으로 판정", "판정 보류")
COLORS = ("#1768ad", "#b3260e", "#747d8b")
MISSED = "놓친 공격"
VICTIMS = (("https_0416", "알려진 피해자"), ("https_0416_new_victim", "새 피해자"))
CSS = """
<style>
@import url("https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/static/pretendard.min.css");
html, body, [data-testid="stApp"], button, input, textarea {font-family:"Pretendard","Malgun Gothic","Noto Sans KR",system-ui,sans-serif}
[data-testid="stApp"] {background:#eceff3}
[data-testid="stMainBlockContainer"] p, [data-testid="stMainBlockContainer"] label, [data-testid="stMainBlockContainer"] li {font-size:1rem}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {font-size:.9rem !important;color:#3f4b5a !important}
.block-container {max-width:1550px;padding-top:2.2rem;padding-bottom:2.5rem}
[data-testid="stSidebar"] {border-right:1px solid #c5ccd6}
[data-testid="stSidebar"] label, [data-testid="stSidebar"] p {font-size:1rem}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap:.65rem}
[data-testid="stVerticalBlockBorderWrapper"] {background:#fff;border:1px solid #c5ccd6 !important;border-radius:6px;box-shadow:0 1px 2px rgba(24,37,52,.08)}
[data-testid="stMainBlockContainer"] [data-testid="stHeading"] h2 {font-size:1.25rem;font-weight:700}
[data-testid="stMainBlockContainer"] [data-testid="stHeading"] h3 {font-size:1.1rem;font-weight:700}
.console-title {margin:0 0 6px;color:#182534}
.console-title p {font-size:.85rem;color:#3f4b5a;margin:0 0 8px}
.console-title p span {color:#1768ad;font-weight:600}
.console-title h1 {font-size:2rem;line-height:1.25;margin:0 0 6px;padding:0;color:#182534}
.console-title .hint {font-size:1rem;margin:0;color:#3f4b5a}
.callout {border-left:4px solid;border-radius:4px;padding:10px 14px;margin:6px 0 14px;font-size:1rem;line-height:1.55;color:#182534}
.callout.info {background:#e8f1fa;border-color:#1768ad}
.callout.bad {background:#fdf2f1;border-color:#b3260e}
.callout.hold {background:#eef0f3;border-color:#747d8b}
.key-grid {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin:4px 0 14px}
.key-card {background:#fff;border:1px solid #c5ccd6;border-radius:6px;padding:16px 20px;box-shadow:0 1px 2px rgba(24,37,52,.08)}
.key-card.miss {background:#fdf2f1;border-color:#e8b4ad}
.key-card .metric-label {font-size:1rem;font-weight:600;color:#182534}
.key-card .metric-value {font-size:2.6rem;line-height:1.25}
.key-card.miss .metric-value {color:#b3260e}
.key-card .metric-note {font-size:.9rem}
.metric-grid {display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
.metric-tile {background:#fff;border:1px solid #c5ccd6;border-radius:6px;padding:10px 14px}
.metric-label,.metric-note {display:block;color:#3f4b5a;font-size:.85rem}
.metric-value {display:block;color:#182534;font-size:1.5rem;line-height:1.4;font-weight:700;white-space:nowrap}
.metric-tile.miss .metric-value {color:#b3260e}
.compare-row {display:grid;grid-template-columns:minmax(90px,120px) 1fr 56px;align-items:center;gap:8px;font-size:.95rem;margin:13px 0}
.compare-track {height:9px;border-radius:3px;background:#e1e7ee;overflow:hidden}
.compare-track span {height:100%;display:block;background:#1768ad}
.compare-track.missed {background:#f3d3cf}
.compare-row strong {text-align:right;font-variant-numeric:tabular-nums}
@media(max-width:620px) {.metric-grid {grid-template-columns:repeat(2,minmax(0,1fr))}}
</style>
"""


@st.cache_resource
def get_model(model_dir):
    return load_model(model_dir)


@st.cache_data(show_spinner="연결을 분석하고 있습니다…")
def analyze_sample(path, capture_sha, table_sha, model_dir):
    model, _ = get_model(model_dir)
    conn, timing = analyze_pcap(path, model)
    if not conn.empty:
        table = pd.read_csv(path + ".match.csv", keep_default_na=False)
        conn = match_to_original(conn, table, capture_sha)
    return conn, timing


@st.cache_data(show_spinner="업로드한 파일을 분석하고 있습니다…")
def analyze_upload(content, model_dir):
    model, _ = get_model(model_dir)
    with TemporaryDirectory() as temp:
        path = Path(temp) / "upload.pcap"
        path.write_bytes(content)
        return analyze_pcap(path, model)


def sample_files(directory):
    for pcap in sorted(directory.glob("*.pcap")):
        table = Path(str(pcap) + ".match.csv")
        if table.is_file() and {f"orig_seq_{i}" for i in range(K)} <= set(pd.read_csv(table, nrows=0).columns):
            yield pcap


def verdict(row):
    if pd.isna(row.predicted):
        return "판정 보류"
    return "정상으로 판정" if row.predicted == "benign" else "공격으로 판정"


def callout(text, tone="info"):
    st.html(f'<div class="callout {tone}">{escape(text)}</div>')


def tiles(metrics):
    def card(title, value, note, tone, cls):
        extra = tone.replace("key", "").strip()
        return (f'<div class="{cls} {extra}"><span class="metric-label">{escape(title)}</span>'
                f'<strong class="metric-value">{escape(value)}</strong><span class="metric-note">{escape(note)}</span></div>')
    key = "".join(card(*m, "key-card") for m in metrics if "key" in m[3])
    small = "".join(card(*m, "metric-tile") for m in metrics if "key" not in m[3])
    st.html((f'<div class="key-grid">{key}</div>' if key else "") + f'<div class="metric-grid">{small}</div>')


def victim_results(scored):
    if "source" not in scored:
        return []
    results = []
    for source, title in VICTIMS:
        group = scored[scored.source.eq(source) & scored.actual.eq("bruteforce_https")]
        if group.empty:
            return []
        results.append((title, int(group.predicted.ne("benign").sum()), len(group)))
    return results


def victim_panel(results):
    lines = []
    for title, hits, total in results:
        ratio = 100 * hits / total
        lines.append(
            f'<div class="compare-row"><span>{title}</span>'
            f'<div class="compare-track {"missed" if not hits else ""}"><span style="width:{ratio:.4f}%"></span></div>'
            f'<strong>{hits}/{total}</strong></div>'
        )
    st.html(
        '<section aria-label="HTTPS 피해자별 탐지">' + "".join(lines) + '</section>'
    )


def timeline_panel(conn):
    a, b = st.columns([1, 2])
    interval = a.selectbox("집계 간격", [15, 30, 60], index=1, format_func=lambda seconds: f"{seconds}초")
    visible = b.multiselect("표시할 판정", VERDICTS, default=VERDICTS)
    if not visible:
        st.info("그래프에 표시할 판정을 선택하세요.")
        return
    elapsed = conn.start_ts - conn.start_ts.min()
    buckets = (elapsed // interval).astype(int)
    counts = pd.crosstab(buckets, conn.apply(verdict, axis=1)).reindex(
        index=range(int(buckets.max()) + 1), columns=list(visible), fill_value=0,
    )
    counts.index = counts.index * interval
    plot = counts.rename_axis("경과 초").reset_index().melt(id_vars="경과 초", var_name="판정", value_name="연결 수")
    chart = alt.Chart(plot).mark_line(point=True, strokeWidth=2.2).encode(
        x=alt.X("경과 초:Q", title="첫 연결 이후 경과 시간 (초)", axis=alt.Axis(tickMinStep=interval)),
        y=alt.Y("연결 수:Q", title=f"연결 수 / {interval}초", axis=alt.Axis(tickMinStep=1)),
        color=alt.Color("판정:N", scale=alt.Scale(domain=list(VERDICTS), range=list(COLORS)),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=[alt.Tooltip("경과 초:Q", format=".0f"), "판정:N", "연결 수:Q"],
    ).properties(height=260).configure_view(stroke=None).configure_axis(labelFontSize=13, titleFontSize=13).configure_legend(labelFontSize=13)
    st.altair_chart(chart, width="stretch")


def connection_panel(conn, scored_ids, capture_id):
    view = conn.assign(
        판정=conn.apply(verdict, axis=1),
        유형=conn.predicted.map(NAMES).fillna("—"),
        연결=conn.client_ip + ":" + conn.client_port.astype(str) + " → " + conn.server_ip,
        채점=conn.index.isin(scored_ids),
    )
    labels = ["공격으로 판정", "정상으로 판정", "판정 보류"]
    has_labels = "actual" in conn
    choices = ["전체", *labels, *([MISSED] if has_labels else [])]
    if st.session_state.get("connection_filter") not in choices:
        st.session_state.connection_filter = "전체"
    pick = st.radio("연결 필터", choices, horizontal=True, key="connection_filter")
    if pick == MISSED:
        view = view[view.채점 & view.actual.ne("benign") & view.predicted.eq("benign")]
        st.caption(f"{len(view):,}건 · 실제 공격이었지만 모델이 정상으로 판정한 연결")
    elif pick != "전체":
        view = view[view.판정.eq(pick)]
    if view.empty:
        st.info("이 판정에 해당하는 연결이 없습니다.")
        return
    view = view.sort_values("판정", key=lambda v: v.map({label: i for i, label in enumerate(labels)}), kind="stable")
    palette = dict(zip(labels, ("#b3260e", "#1d6b02", "#3b434b")))
    columns = ["판정", "유형", "연결", "observation_wait_s"]
    view["채점 상태"] = view.채점.map({True: "채점함", False: "채점 제외"})
    if has_labels:
        attack = view.actual.ne("benign")
        view["결과"] = np.select(
            [view.채점 & ~attack & view.predicted.eq("benign"), view.채점 & ~attack, view.채점 & attack & view.predicted.ne("benign"), view.채점 & attack],
            ["맞힘", "오탐", "잡아낸 공격", MISSED], "—")
        view["실제 유형"] = view.actual.map(NAMES).fillna("—")
        columns.extend(["결과", "실제 유형", "채점 상태"])
    if has_labels:
        columns = ["판정", "유형", "연결", "observation_wait_s", "결과", "실제 유형"]
    table = view[columns].rename(columns={"observation_wait_s": "관측 대기시간 (초)"})
    # 정답 대조가 있으면 색은 결과(맞힘/놓침)에만 쓰고 판정 칸은 중립색으로 둔다(판정 초록 + 결과 빨강의 모순 신호 방지)
    verdict_style = (lambda value: "color:#3b434b;font-weight:700") if has_labels else (lambda value: f"color:{palette[value]};font-weight:700")
    result_style = {"맞힘": "color:#1d6b02", "잡아낸 공격": "color:#1d6b02;font-weight:700", MISSED: "background-color:#fdeceb;color:#b3260e;font-weight:700",
                    "오탐": "background-color:#fdeceb;color:#b3260e;font-weight:700"}
    styled = table.style.map(verdict_style, subset=["판정"])
    if has_labels:
        styled = styled.map(lambda value: result_style.get(value, ""), subset=["결과"])
    left, right = st.columns([3, 2])
    with left:
        selected = st.dataframe(
            styled, hide_index=True, on_select="rerun", selection_mode="single-row", height=420, row_height=36, width="stretch",
            key=f"connections-{capture_id}-{pick}",
            column_config={"관측 대기시간 (초)": st.column_config.NumberColumn(format="%.3f")},
        ).selection.rows
    if not selected and pick == MISSED:
        selected = [0]
    with right, st.container(border=True):
        if not selected:
            st.caption("연결 상세를 보려면 왼쪽 표에서 한 행을 선택하세요.")
            return
        row = view.iloc[selected[0]]
        st.subheader(row.판정)
        st.write(f"{row.유형} · {STATES[row.status]}")
        if pd.notna(row.observation_wait_s):
            st.metric("관측 대기시간", f"{row.observation_wait_s:.3f}초")
        if has_labels and row.채점 and row.actual != "benign" and row.predicted == "benign":
            callout(f"미탐 · 실제 {NAMES[row.actual]} → 모델 판정 정상 (정상 출력 점수 {row.p_benign:.1%})", "bad")
        elif has_labels and pd.notna(row.actual):
            st.caption(f"시험 자료의 정답 · {NAMES[row.actual]}")
        st.caption("앞 10개 패킷의 길이 · 파랑은 클라이언트→서버, 갈색은 서버→클라이언트")
        lens = pd.DataFrame({"순서": range(1, K + 1), "길이": [row[f"len_{i}"] for i in range(K)]})
        lens["방향"] = np.where(lens.길이 >= 0, "전송", "응답")
        st.altair_chart(alt.Chart(lens).mark_bar().encode(
            x=alt.X("순서:O", title="패킷 순서", axis=alt.Axis(labelAngle=0)), y=alt.Y("길이:Q", title="바이트(응답은 음수)"),
            color=alt.Color("방향:N", scale=alt.Scale(domain=["전송", "응답"], range=["#0972d3", "#8a5a00"]), legend=None),
            tooltip=["순서", "길이", "방향"]).properties(height=200).configure_axis(labelFontSize=12, titleFontSize=12), width="stretch")
        if pd.notna(row.predicted):
            with st.expander("유형별 모델 출력"):
                st.bar_chart(pd.Series({NAMES[c]: row[f"p_{c}"] for c in CLASSES}), height=170)


def evaluation_panel(conn, score, timing, meta, capture_id):
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("이 파일의 채점")
        if score is None:
            st.info("정답 자료가 있는 시연 파일을 선택하면 채점 결과가 표시됩니다.")
        else:
            st.write(f"정답 매칭 **{score['matched']:,}개** · 실제 채점 **{score['scored']:,}개**")
            st.dataframe(score["confusion"].rename(index=NAMES, columns=NAMES).rename_axis(index="실제 유형", columns=None), width="stretch")
            st.caption("행은 실제 유형, 열은 모델이 판정한 유형입니다.")
            st.caption(f"10개 미도달 {score['short_total']:,}개 · 그중 종료 확인 후 판정 {score['short_closed_padded']:,}개")
            with st.expander("채점 제외 사유"):
                exclusions = {
                    "연결 시작을 관측하지 못함": score["excluded_midstream"],
                    "종료를 확인하지 못함": score["excluded_short_unconfirmed"],
                    "종료 뒤 추가 데이터 관측": score["excluded_late_payload"],
                    "그 밖의 정답 매칭 실패": score["unmatched"] - score["excluded_midstream_unmatched"],
                    "정답 후보가 여러 개": score["ambiguous"],
                    "원본과 입력이 다름": score["excluded_input_mismatch"],
                }
                st.dataframe(pd.Series(exclusions, name="연결 수"), width="stretch")
                if score["excluded_midstream_unmatched"]:
                    st.caption(f"중간 시작 연결 중 {score['excluded_midstream_unmatched']}개는 정답 매칭에도 실패했습니다.")
    with right, st.container(border=True):
        st.subheader("기존 전체 시험")
        path = ROOT / "outputs" / "results" / f"track_b_four_class_{V2}" / "summary.csv"
        if path.is_file():
            row = pd.read_csv(path).query("kind == 'seq' and k == 10 and model == 'rf'").iloc[0]
            tiles([("Macro-F1 · 3시드 평균", f"{row.macro_f1:.4f}", "전체 시험 기준", "key")])
            st.dataframe(pd.Series({NAMES[c]: f"{row[f'recall_{c}']:.1%}" for c in CLASSES}, name="재현율"), width="stretch")
        st.caption(f"평가 ID · track_b_four_class_{V2}")
    st.subheader("시간 측정")
    reached = conn.loc[conn.status.eq("reached_k"), "observation_wait_s"]
    latency = f"{reached.median():.3f}초" if not reached.empty else "—"
    tiles([("이 파일의 분석 처리시간", f"{timing['total_s']:.3f}초", "프로그램 처리시간", "key"),
           ("10개 관측까지 걸린 시간 · 중앙값", latency, "캡처 패킷 시각 기준", "key")])
    st.caption("관측 시간은 캡처의 패킷 시각 기준입니다. 계획서의 10MB·연결당 10ms 조건은 이 화면 측정과 별도입니다.")
    with st.expander("모델과 파일 정보"):
        st.write(f"모델 {meta['run_id']} · 원본 길이 시퀀스 · 시드 {meta['seed']} · 앞 {meta['k']}개")
        cmp = meta["v2_comparison"]
        st.write(f"기존 시드 0 시험 예측 라벨 일치 {cmp['label_match']:,}/{cmp['rows']:,} · 시험 키 {'일치' if cmp['keys_equal'] else '불일치'}")
        st.code(capture_id, language=None)
        st.caption("64MiB 시연 자료는 최초 10MiB 검토 후 시험 라벨 구성으로 선정한 별도 사례입니다.")


st.set_page_config(page_title="암호화 트래픽 분석", layout="wide", initial_sidebar_state="expanded")
st.html(CSS + """
<header class="console-title">
  <p><span>분석 콘솔</span> &nbsp;›&nbsp; HIKARI-2021</p>
  <h1>암호화 트래픽 분석</h1>
  <p class="hint">저장된 pcap의 연결별 판정과 시험 자료의 탐지 결과를 확인합니다.</p>
</header>
""")
demo_dir, models_dir = DATA_DIR / "demo_pcaps", DATA_DIR / "models"
models = sorted(p for p in models_dir.glob("track_b_demo_*") if (p / "metadata.json").is_file() and (p / "model.joblib").is_file())
if not models:
    st.info("시연 모델을 준비한 뒤 다시 열어 주세요.")
    st.stop()
with st.sidebar:
    st.header("분석 콘솔")
    page = st.radio("메뉴", ["트래픽 개요", "연결 목록", "평가 근거"],
                    label_visibility="collapsed", key="console_page")
    with st.expander("모델 설정"):
        model_path = st.selectbox("저장 모델", models, index=len(models) - 1, format_func=lambda p: p.name.removeprefix("track_b_demo_"))
        st.caption("4개 유형 · 앞 10개 데이터 패킷")

left, right = st.columns([1, 2])
source = left.radio("자료 종류", ["시연 자료", "파일 업로드"], horizontal=True)
samples = list(sample_files(demo_dir)) if source == "시연 자료" else []
sample = right.selectbox("분석할 시연 파일", samples, format_func=lambda p: FILES.get(p.stem, p.stem), placeholder="시연 파일 없음") if source == "시연 자료" else None
upload = right.file_uploader("분석할 pcap 파일", type=["pcap"]) if source == "파일 업로드" else None
if sample is None and upload is None:
    st.info("시연 파일을 준비하거나 pcap 파일을 업로드해 주세요.")
    st.stop()
try:
    _, meta = get_model(str(model_path))
    if sample is not None:
        capture_id = file_sha256(sample)
        conn, timing = analyze_sample(str(sample), capture_id, file_sha256(str(sample) + ".match.csv"), str(model_path))
    else:
        content = upload.getvalue()
        capture_id = sha256(content).hexdigest()
        conn, timing = analyze_upload(content, str(model_path))
except (ValueError, RuntimeError, OSError) as error:
    st.error(f"파일을 분석할 수 없습니다. {error}")
    st.stop()
if conn.empty:
    st.info("분석할 연결이 없습니다. 데이터가 있는 HTTPS 연결을 포함한 pcap을 선택해 주세요.")
    st.stop()

score = score_connections(conn) if sample is not None else None
scored = conn[conn.status.isin(SCORABLE) & conn.match.eq("matched") & conn.input_match] if score is not None else conn.iloc[:0]
victims = victim_results(scored)
metrics = [("분석한 연결", f"{len(conn):,}", "데이터가 있는 HTTPS 연결", "")]
if score is not None:
    attacks = scored[scored.actual.ne("benign")]
    hits = int(attacks.predicted.ne("benign").sum())
    missed_count = len(attacks) - hits
    detection_metrics = [
        (title, f"{detected:,}/{total:,}", "채점한 공격 중 탐지", "key miss" if detected == 0 else "key")
        for title, detected, total in victims
    ] if victims else [
        ("공격 탐지", f"{hits:,}/{len(attacks):,}", "정답이 공격인 연결 중", "key"),
    ]
    metrics += [
        ("채점한 연결", f"{len(scored):,}", f"채점 제외 {len(conn) - len(scored):,}개", ""),
        *detection_metrics,
        ("놓친 공격", f"{missed_count:,}", "정상으로 판정한 공격", "miss"),
        ("정상 오탐", f"{score['benign_false_alarms']:,}/{score['benign_scored']:,}", "정답이 정상인 연결 중", ""),
    ]
else:
    metrics += [
        ("공격으로 판정", f"{int((conn.predicted.notna() & conn.predicted.ne('benign')).sum()):,}", "모델 출력", ""),
        ("판정 보류", f"{int(conn.predicted.isna().sum()):,}", "판정에 필요한 정보 부족", ""),
    ]
callout("저장된 pcap의 오프라인 분석입니다. 연결마다 앞쪽 데이터 패킷을 최대 10개 사용합니다. "
        "학습에 없던 공격 유형이나 새 피해자에 대한 탐지는 보장하지 않습니다.")  # 모든 페이지 위에 고정
if page == "트래픽 개요":
    if sample is not None:
        st.caption("시연용으로 추가 구성한 자료입니다. 최초 HTTPS 10MiB 결과를 확인한 뒤 "
                   "시험 라벨 구성으로 64MiB 분량을 정했습니다.")
    st.subheader("트래픽 요약")
    tiles(metrics)
    if score is not None:
        st.caption(f"정답 매칭 {score['matched']:,}개 · 채점 제외 {len(conn) - len(scored):,}개")
        if missed_count:
            st.button(f"놓친 공격 {missed_count:,}건 보기", type="primary", on_click=lambda: st.session_state.update(
                console_page="연결 목록", connection_filter=MISSED))
    chart_col, result_col = st.columns([2, 1])
    with chart_col, st.container(border=True):
        st.subheader("시간대별 연결 수")
        st.caption("캡처의 연결 시작 시각 기준 · 모델 판정별 집계")
        timeline_panel(conn)
    with result_col, st.container(border=True):
        if victims:
            st.subheader("HTTPS 피해자별 탐지")
            victim_panel(victims)
            st.caption("분모는 이 파일에서 채점한 공격 연결 수입니다.")
        else:
            st.subheader("판정별 연결 수")
            counts = conn.apply(verdict, axis=1).value_counts().reindex(VERDICTS, fill_value=0)
            st.dataframe(counts.rename("연결 수"), width="stretch")
    with st.container(border=True):
        st.subheader("공격으로 판정된 연결")
        preview = conn[conn.predicted.notna() & conn.predicted.ne("benign")]
        st.caption(f"{len(preview):,}개 · 최대 8개 표시. 연결 상세는 왼쪽의 연결 목록에서 확인할 수 있습니다.")
        if not preview.empty:
            summary = preview.head(8).assign(유형=lambda x: x.predicted.map(NAMES))
            st.dataframe(summary[["client_ip", "server_ip", "유형", "observation_wait_s"]].rename(
                columns={"client_ip": "출발지", "server_ip": "목적지", "observation_wait_s": "관측 대기시간 (초)"}
            ), width="stretch", hide_index=True, column_config={"관측 대기시간 (초)": st.column_config.NumberColumn(format="%.3f")})
elif page == "연결 목록":
    st.subheader("연결 목록")
    connection_panel(conn, scored.index, capture_id)
else:
    evaluation_panel(conn, score, timing, meta, capture_id)
