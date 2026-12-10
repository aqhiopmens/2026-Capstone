const STATUS = { attack: "공격", suspect: "의심", normal: "정상", hold: "보류" };
const TYPE = { probing: "Probing", bruteforce_xml: "XML 무차별 대입", bruteforce_https: "HTTPS 무차별 대입" };
const PROB_COLS = [["benign", "정상"], ["probing", "Probing"], ["bruteforce_xml", "XML 무차별"], ["bruteforce_https", "HTTPS 무차별"]];
const HOLD_REASON = { confidence: "확신 부족", input: "입력 부족", midstream: "중간부터 잡힘" };
const HOLD_HINT = { confidence: "끝까지 봐도 어느 쪽으로도 확신하지 못함", input: "패킷이 모자라고 연결 종료도 확인되지 않음", midstream: "연결 시작 부분이 캡처에 없음" };
const HOLD_ICON = {
  confidence: '<circle cx="10" cy="10" r="7.25"/><path d="M8 8a2 2 0 113 1.7c-.7.4-1 .8-1 1.6M10 13.8v.01"/>',
  input: '<path d="M3.5 10h7"/><path d="M13 10h.01M16 10h.01"/><path d="M3.5 6v8"/>',
  midstream: '<path d="M4 10h11m0 0l-3.5-3.5M15 10l-3.5 3.5"/><path d="M4 6.5v7" stroke-dasharray="1.5 2"/>',
};
const VIEWS = { home: "개요", conns: "통신", hold: "판단 보류", outside: "범위 밖", info: "정보" };
const HOME = ["attack", "suspect", "normal"];
const PAGE = 10;

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const badge = (status) => `<span class="badge s-${status}">${STATUS[status] ?? "범위 밖"}</span>`;
const typeTag = (t) => (TYPE[t] ? `<span class="type type-${t}">${TYPE[t]}</span>` : "");
// IP와 포트를 나눠 칠한다(role: client | server)
const ep = (s, role) => { const i = String(s ?? "").lastIndexOf(":"); return i < 0 ? esc(s) : `<span class="ip ip-${role}">${esc(s.slice(0, i))}</span><span class="port">:${esc(s.slice(i + 1))}</span>`; };
const pct = (p) => `${Math.round(p * 100)}%`;
const fmt = (n) => n.toLocaleString("ko-KR");

let data = null;
let filter = { status: "all", type: "all", q: "" };
let stage = "upload";
const pages = { home: 1, hold: 1, outside: 1 };
let list = [];      // 지금 화면의 연결 목록(상세 패널 ↑↓ 이동용, 페이지를 넘어간다)
let openId = null;

// ── 화면 전환(주소 #home · #hold · #outside · #info) ──
function showView(view) {
  if (!VIEWS[view] || (!data && ["conns", "hold", "outside"].includes(view))) view = "home";
  for (const v of Object.keys(VIEWS)) $(`view-${v}`).hidden = v !== view;
  document.querySelectorAll(".nav a").forEach((a) => a.toggleAttribute("aria-current", a.dataset.view === view));
  if (view === "home") setStage(stage); else $("page-title").textContent = VIEWS[view];
  closeDetail();
  closeMenu();
  if (data && view === "conns") renderHomeRows();
  if (data && view === "hold") renderHold();
  if (data && view === "outside") renderOutside();
}
window.addEventListener("hashchange", () => showView(location.hash.slice(1)));

// 좁은 화면: 사이드바를 서랍으로
const closeMenu = () => { document.body.classList.remove("menu-open"); $("menu-btn").setAttribute("aria-expanded", "false"); $("scrim").hidden = true; };
$("menu-btn").addEventListener("click", () => { document.body.classList.add("menu-open"); $("menu-btn").setAttribute("aria-expanded", "true"); $("scrim").hidden = false; });
$("scrim").addEventListener("click", closeMenu);

// ── 업로드: 파일 선택, 화면 어디든 끌어다 놓기, 예시 파일 ──
const fileInput = $("file");
fileInput.addEventListener("change", () => { fileInput.files[0] && upload(fileInput.files[0]); fileInput.value = ""; });
$("open-other").addEventListener("click", () => fileInput.click());
let dragDepth = 0;
document.addEventListener("dragenter", (e) => { e.preventDefault(); dragDepth++; document.body.classList.add("dragging"); });
document.addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; document.body.classList.remove("dragging"); } });
document.addEventListener("dragover", (e) => e.preventDefault());
document.addEventListener("drop", (e) => {
  e.preventDefault(); dragDepth = 0; document.body.classList.remove("dragging");
  e.dataTransfer.files[0] && upload(e.dataTransfer.files[0]);
});


// ── 분석: 서버가 한 줄씩 보내는 진행 단계(NDJSON)를 읽어 단계 표시를 채운다 ──
const STEPS = [
  ["upload", "파일 올리기"], ["read", "패킷 읽기"], ["flows", "TLS 연결 묶기"], ["judge", "연결마다 판정"], ["outside", "범위 밖 연결 정리"],
];
let stepState = {};

function startAnalyze(name, withUpload) {
  stepState = Object.fromEntries(STEPS.map(([k]) => [k, { state: "todo", detail: "" }]));
  if (!withUpload) stepState.upload = { state: "skip", detail: "예시 파일" };
  $("msg").innerHTML = ""; $("msg").className = "msg";
  $("progress-title").textContent = name;
  setStage("analyze");
  if (location.hash !== "#home" && location.hash !== "") location.hash = "home";
  drawSteps(0);
}

// 진행률: 올리기 0–20, 읽기 25, 묶기 40, 판정 40–90, 정리 95
function onEvent(ev) {
  const mark = (k, detail = "") => {
    const i = STEPS.findIndex(([x]) => x === k);
    STEPS.slice(0, i).forEach(([x]) => stepState[x].state !== "skip" && (stepState[x].state = "done"));
    stepState[k] = { state: "active", detail };
  };
  if (ev.step === "upload") { mark("upload", `${Math.round(ev.ratio * 100)}%`); return drawSteps(ev.ratio * 20); }
  if (ev.step === "read") { mark("read"); return drawSteps(25); }
  if (ev.step === "flows") { mark("flows"); stepState.flows.detail = `${fmt(ev.n)}개`; return drawSteps(40); }
  if (ev.step === "judge") { stepState.flows.state = "done"; mark("judge", `${ev.done} / ${ev.total} 확인 시점`); return drawSteps(40 + 50 * ev.done / ev.total); }
  if (ev.step === "outside") { stepState.judge.state = "done"; stepState.judge.detail = "완료"; mark("outside"); return drawSteps(95); }
}

function drawSteps(pctDone) {
  $("an-fill").style.width = `${pctDone}%`;
  $("an-pct").textContent = `${Math.round(pctDone)}%`;
  $("an-steps").innerHTML = STEPS.map(([k, label]) => {
    const { state, detail } = stepState[k];
    return `<li class="st-${state}"><span class="st-icon" aria-hidden="true"></span><span>${label}</span><span class="st-detail">${esc(detail)}</span></li>`;
  }).join("");
}

// 응답 본문을 줄 단위로 읽는다(마지막 줄이 result 또는 error)
function feed(buffer, name) {
  const lines = buffer.split("\n");
  for (const line of lines.slice(0, -1)) {
    if (!line.trim()) continue;
    const ev = JSON.parse(line);
    if (ev.result) return finish(ev.result);
    if (ev.error) return showError(ev.error, name);
    onEvent(ev);
  }
  return lines[lines.length - 1];
}

function upload(file) {
  startAnalyze(file.name, true);
  const body = new FormData();
  body.append("file", file);
  const xhr = new XMLHttpRequest();
  let seen = 0;
  xhr.open("POST", "/analyze");
  xhr.upload.onprogress = (e) => e.lengthComputable && onEvent({ step: "upload", ratio: e.loaded / e.total });
  xhr.onprogress = () => { const rest = feed(xhr.responseText.slice(seen), file.name); seen = xhr.responseText.length - (rest ?? "").length; };
  xhr.onload = () => { if (xhr.status !== 200) return showError(xhr.status === 413 ? "format" : "server", file.name); feed(xhr.responseText.slice(seen) + "\n", file.name); };
  xhr.onerror = () => showError("server", file.name);
  xhr.send(body);
}


// 단계: upload(파일 고르기) · analyze(분석 중) · result(결과)
function setStage(next) {
  stage = next;
  $("upload").hidden = stage !== "upload";
  $("progress").hidden = stage !== "analyze";
  $("result").hidden = stage !== "result";
  const n = { upload: 1, analyze: 2, result: 3 }[stage];
  document.querySelectorAll("#stepper li").forEach((li) => {
    const k = +li.dataset.step;
    li.className = k < n ? "done" : k === n ? "now" : "";
  });
  $("step-result").disabled = !data || stage === "result";
  $("step-upload").disabled = stage === "upload";
  if (stage !== "analyze") $("page-title").textContent = stage === "upload" ? "pcap 분석" : "개요";
  else $("page-title").textContent = "분석 중";
}
$("brand").addEventListener("click", (e) => { e.preventDefault(); if (location.hash !== "#home") location.hash = "home"; setStage("upload"); closeMenu(); });
$("step-upload").addEventListener("click", () => { location.hash = "home"; setStage("upload"); });
$("step-result").addEventListener("click", () => { location.hash = "home"; setStage("result"); });


function finish(json) {
  data = json;
  filter = { status: "all", type: "all", q: "" };
  Object.keys(pages).forEach((k) => (pages[k] = 1));
  holdReason = "all"; outProto = "all";
  renderHome();
  setStage("result");
  showView("home");
}

function showError(code, name) {
  setStage(data ? "result" : "upload");
  const msg = $("msg");
  if (code === "pcapng") {
    msg.innerHTML = `<strong>${esc(name)}은 pcapng 형식입니다.</strong> classic pcap으로 바꾼 뒤 다시 올려 주세요.
      <code>editcap -F pcap 입력.pcapng 출력.pcap</code><span>editcap은 Wireshark와 함께 설치됩니다.</span>`;
  } else if (code === "format") {
    msg.innerHTML = `<strong>${esc(name)}은 읽을 수 있는 pcap 파일이 아닙니다.</strong> classic pcap(이더넷) 형식만 받습니다.`;
  } else {
    msg.innerHTML = `<strong>분석하지 못했습니다.</strong> 서버가 켜져 있는지 확인하고 다시 시도해 주세요.`;
  }
  msg.className = "msg error";
}

// ── 페이지 번호: 현재 쪽 주변 5개, 처음·끝은 항상, 사이가 비면 … ──
function pager(el, total, cur, go) {
  if (total <= 1) return (el.innerHTML = "");
  const lo = Math.max(1, Math.min(cur - 2, total - 4)), hi = Math.min(total, lo + 4);
  const nums = [];
  if (lo > 1) nums.push(1, ...(lo > 2 ? ["…"] : []));
  for (let n = lo; n <= hi; n++) nums.push(n);
  if (hi < total) nums.push(...(hi < total - 1 ? ["…"] : []), total);
  el.innerHTML = `<nav class="pages" aria-label="페이지">
    <button type="button" data-page="${cur - 1}" ${cur === 1 ? "disabled" : ""} aria-label="이전 페이지">‹</button>
    ${nums.map((n) => (n === "…" ? `<span class="gap">…</span>` : `<button type="button" data-page="${n}" ${n === cur ? 'aria-current="page"' : ""}>${n}</button>`)).join("")}
    <button type="button" data-page="${cur + 1}" ${cur === total ? "disabled" : ""} aria-label="다음 페이지">›</button>
  </nav>`;
  el.querySelectorAll("[data-page]").forEach((b) => b.addEventListener("click", () => go(+b.dataset.page)));
}

// 행을 누르면 상세 패널. 같은 동작을 개요·보류 표가 함께 쓴다.
function bindRows(tbody) {
  tbody.querySelectorAll("tr[data-id]").forEach((tr) => {
    const open = () => openDetail(+tr.dataset.id);
    tr.addEventListener("click", open);
    tr.addEventListener("keydown", (e) => e.key === "Enter" && open());
  });
}

// ── 개요 ──
function renderHome() {
  const conns = data.connections;
  const home = conns.filter((c) => HOME.includes(c.status));
  const holds = conns.filter((c) => c.status === "hold");
  const count = (s) => home.filter((c) => c.status === s).length;

  $("file-card").hidden = false;
  // 시연용 혼합 예시는 골라 합친 파일이라 건수가 성능을 뜻하지 않는다는 점을 결과 위에 적는다
  $("demo-note").hidden = !data.file.startsWith("mixed");
  $("file-name").textContent = data.file;
  $("file-meta").textContent = `TLS 연결 ${fmt(home.length + holds.length)}개 · ${data.processing_s.toFixed(1)}초 처리`;
  $("top-meta").textContent = data.file;
  $("open-other").lastChild.textContent = "다른 pcap 열기";
  document.body.classList.add("has-data");

  const attackTypes = Object.keys(TYPE).map((t) => [t, home.filter((c) => c.status === "attack" && c.type === t).length]);
  const maxType = Math.max(1, ...attackTypes.map(([, n]) => n));
  // 요약 카드: 아이콘 · 건수 · 개요 목록 대비 비율 · 비율 막대
  const tot = Math.max(home.length, 1);
  const share = (n) => `${((n / tot) * 100).toFixed(n && n < tot / 100 ? 1 : 0)}%`;
  const ICON = {
    attack: '<path d="M10 2.5l6 2.2v4.6c0 3.6-2.5 6.6-6 8.2-3.5-1.6-6-4.6-6-8.2V4.7l6-2.2z"/><path d="M10 7v3.5M10 13v.01"/>',
    suspect: '<circle cx="10" cy="10" r="7.25"/><path d="M8 8a2 2 0 113 1.7c-.7.4-1 .8-1 1.6M10 13.8v.01"/>',
    normal: '<circle cx="10" cy="10" r="7.25"/><path d="M6.8 10.2l2.2 2.2 4.2-4.6"/>',
    more: '<circle cx="10" cy="10" r="7.25"/><path d="M8 7.5v5M12 7.5v5"/>',
  };
  const head = (k, label, n) => `<div class="stat-head"><span class="ico ico-${k}"><svg viewBox="0 0 20 20" aria-hidden="true">${ICON[k]}</svg></span><span class="label">${label}</span>${n == null ? "" : `<span class="share">${share(n)}</span>`}</div>`;
  const shareBar = (k, n) => `<div class="share-bar s-bar-${k}"><span style="width:${(n / tot) * 100}%"></span></div>`;
  const holdBy = Object.keys(HOLD_REASON).map((r) => [r, holds.filter((c) => c.reason === r).length]).filter(([, n]) => n);
  const protos = {};
  data.outside.forEach((o) => (protos[o.protocol] = (protos[o.protocol] ?? 0) + 1));
  const topProto = Object.entries(protos).sort((a, b) => b[1] - a[1]).slice(0, 2);
  $("summary").innerHTML = `
    <div class="card stat stat-attack go-card" data-go="attack" role="button" tabindex="0" title="통신에서 공격만 보기">
      ${head("attack", "공격", count("attack"))}
      <span class="n">${fmt(count("attack"))}</span>
      <ul class="types" aria-label="유형별 공격">${attackTypes.map(([t, n]) => `
        <li class="type-${t} ${n ? "" : "zero"}"><span class="t">${TYPE[t]}</span><span class="track"><span style="width:${(n / maxType) * 100}%"></span></span><span class="num">${fmt(n)}</span></li>`).join("")}</ul>
    </div>
    <div class="card stat stat-suspect go-card" data-go="suspect" role="button" tabindex="0" title="통신에서 의심만 보기">
      ${head("suspect", "의심", count("suspect"))}
      <span class="n">${fmt(count("suspect"))}</span>
      ${shareBar("suspect", count("suspect"))}
      <span class="hint">공격 쪽이지만 확신이 부족한 연결(실제로는 정상일 수도 있음)</span>
    </div>
    <div class="card stat stat-normal go-card" data-go="normal" role="button" tabindex="0" title="통신에서 정상만 보기">
      ${head("normal", "정상", count("normal"))}
      <span class="n">${fmt(count("normal"))}</span>
      ${shareBar("normal", count("normal"))}
      <span class="hint">지원하는 공격 유형에 해당하지 않음</span>
    </div>
    <div class="card stat stat-more">
      ${head("more", "판단 보류 · 범위 밖")}
      <a class="more-line" href="#hold"><span class="n">${fmt(holds.length)}</span><span>판단 보류</span><span class="go">›</span>
        <span class="sub">${holdBy.map(([r, n]) => `${HOLD_REASON[r].replace(/\(.*\)/, "")} ${fmt(n)}`).join(" · ") || "없음"}</span></a>
      <a class="more-line" href="#outside"><span class="n">${fmt(data.outside.length)}</span><span>범위 밖</span><span class="go">›</span>
        <span class="sub">${topProto.map(([p, n]) => `${esc(p)} ${fmt(n)}`).join(" · ") || "없음"}</span></a>
    </div>`;

  const types = [...new Set(home.filter((c) => c.type).map((c) => c.type))];
  $("filters").innerHTML = `
    <div class="seg" role="group" aria-label="상태">
      ${[["all", "전체", home.length], ...HOME.map((s) => [s, STATUS[s], count(s)])]
        .map(([v, l, n]) => `<button type="button" data-status="${v}" aria-pressed="${filter.status === v}">${l} <span class="num">${fmt(n)}</span></button>`).join("")}
    </div>
    <select id="type-filter" aria-label="유형">
      <option value="all">모든 유형</option>
      ${types.map((t) => `<option value="${t}" ${filter.type === t ? "selected" : ""}>${TYPE[t]}</option>`).join("")}
    </select>
    <form class="search" id="ip-form" role="search"><input type="search" id="ip-q" placeholder="IP 검색" value="${esc(filter.q)}" aria-label="IP 검색"><button type="submit" class="search-btn" aria-label="검색"><svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="9" cy="9" r="5.5"/><path d="M13.5 13.5L17 17"/></svg></button></form>
    <button type="button" class="ghost-btn" id="csv-btn"><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 4v9m0 0l-3.5-3.5M10 13l3.5-3.5M4 15.5h12"/></svg>CSV 내보내기</button>
    <span class="shown" id="shown"></span>`;
  $("filters").querySelectorAll("[data-status]").forEach((b) => b.addEventListener("click", () => { filter.status = b.dataset.status; pages.home = 1; renderHome(); }));
  $("type-filter").addEventListener("change", (e) => { filter.type = e.target.value; pages.home = 1; renderHome(); });
  // 검색은 돋보기 버튼(또는 엔터)을 눌렀을 때. 칸을 비우면(✕ 포함) 바로 전체로 돌아간다.
  $("ip-form").addEventListener("submit", (e) => { e.preventDefault(); filter.q = $("ip-q").value.trim(); pages.home = 1; renderHomeRows(); });
  $("ip-q").addEventListener("input", (e) => { if (!e.target.value && filter.q) { filter.q = ""; pages.home = 1; renderHomeRows(); } });
  $("csv-btn").addEventListener("click", exportCsv);
  renderSpeed(home);
  renderTopIps(home);
  renderFileInfo(home, holds);
  $("nav-conns").textContent = fmt(home.length);
  $("all-conns").textContent = `연결 ${fmt(home.length)}건 모두 보기 →`;
  $("all-conns").onclick = (e) => { e.preventDefault(); goConns({ status: "all", type: "all", q: "" }); };
  document.querySelectorAll("[data-go]").forEach((el) => {
    const go = () => goConns({ status: el.dataset.go, type: "all", q: "" });
    el.addEventListener("click", go);
    el.addEventListener("keydown", (e) => e.key === "Enter" && go());
  });
  renderHomeRows(home);
}

function renderHomeRows(home = data.connections.filter((c) => HOME.includes(c.status))) {
  list = home
    .filter((c) => (filter.status === "all" || c.status === filter.status) && (filter.type === "all" || c.type === filter.type)
      && (!filter.q || c.client.includes(filter.q) || c.server.includes(filter.q)))
    .sort((a, b) => a.start - b.start);  // 원래 캡처 시각 순서(연결 시작 시각)
  const total = Math.max(1, Math.ceil(list.length / PAGE));
  pages.home = Math.min(pages.home, total);
  const from = (pages.home - 1) * PAGE;
  const rows = list.slice(from, from + PAGE);
  $("empty").hidden = list.length > 0;
  $("shown").textContent = list.length ? `${fmt(list.length)}건 중 ${fmt(from + 1)}–${fmt(from + rows.length)}` : "";
  $("rows").innerHTML = rows.map((c) => `
    <tr data-id="${c.id}" tabindex="0" class="${c.id === openId ? "open" : ""}">
      <td>${badge(c.status)}</td>
      <td>${typeTag(c.type)}</td>
      <td class="mono">${ep(c.client, "client")}</td>
      <td class="mono">${ep(c.server, "server")}</td>
      <td class="num">${when(c)}</td>
    </tr>`).join("");
  bindRows($("rows"));
  pager($("pager"), total, pages.home, (n) => { pages.home = n; renderHomeRows(); $("filters").scrollIntoView({ block: "nearest" }); });
}

// 상위 IP: 클라이언트·서버 IP별 연결 수(공격 / 전체), 누르면 그 IP로 검색
// 개요 카드·상위 IP에서 통신 화면으로: 필터를 정해 두고 연다
// 상위 IP: 클라이언트·서버 IP별 연결 수(공격 / 전체). 누르면 통신이 그 IP로 검색된 채 열린다.
function renderTopIps(home) {
  const top = (role) => {
    const m = new Map();
    for (const c of home) {
      const ip = ipOf(c[role]);
      const r = m.get(ip) ?? { ip, total: 0, attack: 0 };
      r.total++; if (c.status === "attack") r.attack++;
      m.set(ip, r);
    }
    return [...m.values()].sort((a, b) => b.attack - a.attack || b.total - a.total).slice(0, 5);
  };
  for (const [role, el] of [["client", "top-clients"], ["server", "top-servers"]]) {
    $(el).innerHTML = top(role).map((r) => `
      <li><button type="button" data-ip="${esc(r.ip)}" title="통신에서 ${esc(r.ip)} 검색"><span class="ip ip-${role}">${esc(r.ip)}</span>
        <span class="ip-count"><b class="${r.attack ? "hot" : ""}">${fmt(r.attack)}</b> / ${fmt(r.total)}</span></button></li>`).join("")
      || `<li class="empty">연결이 없습니다</li>`;
    $(el).querySelectorAll("[data-ip]").forEach((b) => b.addEventListener("click", () => goConns({ q: b.dataset.ip, status: "all", type: "all" })));
  }
}

function goConns(f) {
  filter = { ...filter, ...f };
  pages.home = 1;
  renderHome();
  location.hash === "#conns" ? showView("conns") : (location.hash = "conns");
}

const ipOf = (ep) => ep.slice(0, ep.lastIndexOf(":"));
const secs = (v) => `${v < 1 ? v.toFixed(2) : v.toFixed(1)}초`;
const median = (xs) => { const a = [...xs].sort((x, y) => x - y); return a.length ? a[Math.floor((a.length - 1) / 2)] : null; };

// 판정 속도: 상태별로 연결 시작부터 판정까지 걸린 시간·패킷 순번의 중앙값
function renderSpeed(home) {
  const K = 20;   // 모델이 보는 최대 데이터 패킷 수(막대 칸 수)
  $("speed").innerHTML = HOME.map((k) => {
    const cs = home.filter((c) => c.status === k && c.decided_s != null);
    if (!cs.length) return `<li>${badge(k)}<span class="sub">해당 연결 없음</span></li>`;
    const n = median(cs.map((c) => c.decided_k));
    return `<li>${badge(k)}<span class="kbar kbar-${k}" style="--k:${n};--K:${K}" role="img" aria-label="${K}개 중 ${n}번째 데이터 패킷에서 판정"></span><span class="sub">${n}번째</span><b>${secs(median(cs.map((c) => c.decided_s)))}</b></li>`;
  }).join("");
}

// 파일 정보 한 줄: 캡처 기간 · 패킷 · 연결(TLS 비율) · 처리 시간
function renderFileInfo(home, holds) {
  const cap = data.capture;
  const tls = home.length + holds.length, all = tls + data.outside.length;
  const when = (t) => new Date(t * 1000);
  const fmtDT = (d) => d.toLocaleString("ko-KR", { year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", hour12: false });
  const fmtT = (d) => d.toLocaleTimeString("ko-KR", { hour: "2-digit", minute: "2-digit", hour12: false });
  let period = "";
  if (cap?.first != null) {
    const a = when(cap.first), b = when(cap.last), sameDay = a.toDateString() === b.toDateString();
    const dur = cap.last - cap.first;
    const len = dur < 60 ? `${dur.toFixed(0)}초` : dur < 3600 ? `${Math.floor(dur / 60)}분 ${Math.round(dur % 60)}초` : dur < 172800 ? `${(dur / 3600).toFixed(1)}시간` : `${Math.round(dur / 86400)}일`;
    period = `<span><b>캡처 기간</b> ${fmtDT(a)} ~ ${sameDay ? fmtT(b) : fmtDT(b)} (${len})</span>`;
  }
  $("fileinfo").innerHTML = [period,
    cap?.packets ? `<span><b>패킷</b> ${fmt(cap.packets)}개</span>` : "",
    `<span><b>연결</b> ${fmt(all)}개 중 TLS ${fmt(tls)}개 (${all ? Math.round((tls / all) * 100) : 0}%)</span>`,
    `<span><b>처리 시간</b> ${data.processing_s.toFixed(1)}초</span>`].filter(Boolean).join("");
}

// CSV: 지금 필터·검색이 적용된 목록 전체(모든 페이지)
function exportCsv() {
  const head = ["상태", "유형", "클라이언트", "서버", "판정 패킷", "판정 시각(초)", "데이터 패킷"];
  const cell = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const rows = list.map((c) => [STATUS[c.status], TYPE[c.type] ?? "", c.client, c.server, c.padded ? "종료 시" : c.decided_k, c.decided_s, c.payload_packets]);
  const csv = "﻿" + [head, ...rows].map((r) => r.map(cell).join(",")).join("\r\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  a.download = `${data.file.replace(/\.pcap$/i, "")}_판정.csv`;
  a.click();
  URL.revokeObjectURL(a.href);
}

const when = (c) => (c.decided_k == null ? "" : c.padded ? `<span class="tag">종료 시<span class="tag-s"> · ${c.decided_s}초</span></span>` : `<span class="tag">${c.decided_k}번째<span class="tag-s"> · ${c.decided_s}초</span></span>`);

// ── 판단 보류 ──
// 보류 이유마다 사용자가 할 수 있는 일
const HOLD_TODO = {
  confidence: "행을 눌러 확률 흐름을 직접 확인",
  input: "연결이 끝날 때까지 캡처하면 판정 가능",
  midstream: "연결 시작부터 캡처하면 판정 가능",
};
const ATTACKS = ["probing", "bruteforce_xml", "bruteforce_https"];
let holdReason = "all";
let outProto = "all";

// 보류 연결이 어느 쪽에 가장 가까웠나: 확인 시점 중 가장 높았던 공격 확률 vs 마지막 정상 확률
function closest(c) {
  if (!c.checks.length) return null;
  let t = null, a = -1;
  for (const ch of c.checks) for (const k of ATTACKS) if (ch.p[k] > a) { a = ch.p[k]; t = k; }
  const b = c.checks[c.checks.length - 1].p.benign;
  return { t, attack: a, benign: b };
}

function renderHold() {
  const all = data.connections.filter((c) => c.status === "hold");
  $("hold-reasons").innerHTML = Object.keys(HOLD_REASON).map((r) => {
    const n = all.filter((c) => c.reason === r).length;
    return `<button type="button" class="card reason r-${r}" data-reason="${r}" aria-pressed="${holdReason === r}" ${n ? "" : "disabled"}>
      <span class="r-head"><span class="ico"><svg viewBox="0 0 20 20" aria-hidden="true">${HOLD_ICON[r]}</svg></span><strong>${HOLD_REASON[r]}</strong><span class="n">${fmt(n)}</span></span>
      <span class="hint">${HOLD_HINT[r]}</span>
      <span class="todo"><b>할 일</b>${HOLD_TODO[r]}</span></button>`;
  }).join("");
  $("hold-reasons").querySelectorAll("[data-reason]").forEach((b) => b.addEventListener("click", () => {
    holdReason = holdReason === b.dataset.reason ? "all" : b.dataset.reason; pages.hold = 1; renderHold();
  }));
  const holds = all.filter((c) => holdReason === "all" || c.reason === holdReason)
    .map((c) => ({ c, near: closest(c) }))
    .sort((x, y) => (y.near?.attack ?? -1) - (x.near?.attack ?? -1));
  list = holds.map((h) => h.c);
  $("hold-table").classList.toggle("one-reason", holdReason !== "all");
  $("hold-filter-note").innerHTML = holdReason === "all" ? "" : `<span class="chip">${HOLD_REASON[holdReason]}<button type="button" id="hold-clear" aria-label="거르기 해제">✕</button></span>`;
  $("hold-clear")?.addEventListener("click", () => { holdReason = "all"; pages.hold = 1; renderHold(); });
  const total = Math.max(1, Math.ceil(holds.length / PAGE));
  pages.hold = Math.min(pages.hold, total);
  const from = (pages.hold - 1) * PAGE;
  const rows = holds.slice(from, from + PAGE);
  $("hold-empty").hidden = holds.length > 0;
  $("hold-shown").textContent = holds.length ? `${fmt(holds.length)}건 중 ${fmt(from + 1)}–${fmt(from + rows.length)}` : "";
  // 정렬 기준과 같은 값(가장 높았던 공격 확률)을 보여 주고, 정상 쪽이 더 높았으면 작게 덧붙인다
  const nearCell = (n) => !n ? `<span class="muted">확률 없음</span>`
    : `${typeTag(n.t)} <span class="near-p">${pct(n.attack)}</span>${n.benign > n.attack ? `<span class="near-benign">정상 ${pct(n.benign)}</span>` : ""}`;
  $("hold-rows").innerHTML = rows.map(({ c, near }) => `
    <tr data-id="${c.id}" tabindex="0" class="${c.id === openId ? "open" : ""}">
      <td>${nearCell(near)}</td>
      <td class="col-reason"><span class="reason-tag r-${c.reason}">${HOLD_REASON[c.reason]}</span></td>
      <td class="mono">${ep(c.client, "client")}</td>
      <td class="mono">${ep(c.server, "server")}</td>
      <td class="num">${c.payload_packets ?? "-"}</td>
    </tr>`).join("");
  bindRows($("hold-rows"));
  pager($("hold-pager"), total, pages.hold, (n) => { pages.hold = n; renderHold(); });
}

// ── 범위 밖: 프로토콜 막대를 눌러 거르고, 고른 프로토콜의 상위 끝점을 보여 준다 ──
function renderOutside() {
  const all = data.outside;
  const counts = {};
  all.forEach((o) => (counts[o.protocol] = (counts[o.protocol] ?? 0) + 1));
  const sorted = Object.entries(counts).sort((a, b) => b[1] - a[1]);
  const max = Math.max(1, ...sorted.map(([, n]) => n));
  $("proto-bars").innerHTML = sorted.map(([p, n], i) => `
    <li class="p${i % 6}"><button type="button" data-proto="${esc(p)}" aria-pressed="${outProto === p}"><span class="p-name">${esc(p)}</span><span class="track"><span style="width:${(n / max) * 100}%"></span></span><span class="num">${fmt(n)}</span></button></li>`).join("")
    || `<li class="empty">범위 밖 연결이 없습니다</li>`;
  $("proto-bars").querySelectorAll("[data-proto]").forEach((b) => b.addEventListener("click", () => {
    outProto = outProto === b.dataset.proto ? "all" : b.dataset.proto; pages.outside = 1; renderOutside();
  }));
  const out = all.filter((o) => outProto === "all" || o.protocol === outProto);
  $("out-filter-note").innerHTML = outProto === "all" ? "" : `<span class="chip">${esc(outProto)}<button type="button" id="out-clear" aria-label="거르기 해제">✕</button></span>`;
  $("out-clear")?.addEventListener("click", () => { outProto = "all"; pages.outside = 1; renderOutside(); });
  // 고른 프로토콜의 상위 끝점(양 끝을 함께 센다)
  if (outProto !== "all") {
    const m = new Map();
    for (const o of out) for (const e of [o.client, o.server]) {
      const ip = (e || "").slice(0, (e || "").lastIndexOf(":")) || e;
      if (ip) m.set(ip, (m.get(ip) ?? 0) + 1);
    }
    const topEp = [...m.entries()].sort((a, b) => b[1] - a[1]).slice(0, 5);
    $("out-endpoints").innerHTML = `<span class="ep-label">자주 나온 끝점</span>${topEp.map(([ip, n]) => `<span class="ep"><span class="mono">${esc(ip)}</span> ${fmt(n)}건</span>`).join("")}`;
    $("out-endpoints").hidden = !topEp.length;
  } else $("out-endpoints").hidden = true;
  const total = Math.max(1, Math.ceil(out.length / PAGE));
  pages.outside = Math.min(pages.outside, total);
  const from = (pages.outside - 1) * PAGE;
  const rows = out.slice(from, from + PAGE);
  $("out-empty").hidden = out.length > 0;
  $("out-shown").textContent = out.length ? `${fmt(out.length)}건 중 ${fmt(from + 1)}–${fmt(from + rows.length)}` : "";
  $("out-rows").innerHTML = rows.map((o) => `
    <tr><td>${esc(o.protocol)}</td><td class="mono">${ep(o.client, "client")}</td><td class="mono">${ep(o.server, "server")}</td><td class="num">${fmt(o.packets)}</td></tr>`).join("");
  pager($("out-pager"), total, pages.outside, (n) => { pages.outside = n; renderOutside(); });
}

// ── 연결 상세: 표 옆 고정 패널(모달 아님), ↑↓로 이전·다음 ──
function openDetail(id) {
  const c = data.connections.find((x) => x.id === id);
  if (!c) return;
  openId = id;
  document.querySelectorAll("tr.open").forEach((tr) => tr.classList.remove("open"));
  document.querySelectorAll(`tr[data-id="${id}"]`).forEach((tr) => tr.classList.add("open"));
  const decidedLine = c.decided_k == null ? "판정 없음"
    : c.padded ? `연결 종료 시점(데이터 패킷 ${c.payload_packets}개) · 연결 시작 후 ${c.decided_s}초`
    : `${c.decided_k}번째 데이터 패킷 · 연결 시작 후 ${c.decided_s}초`;
  const lead = (ch) => ATTACKS.reduce((x, y) => (ch.p[y] > ch.p[x] ? y : x));
  const di = c.checks.findIndex((ch) => ch.k === c.decided_k);   // 판정한 확인 시점(없으면 -1)
  const hit = c.checks[di];
  const probLine = !hit ? "" : c.status === "normal" ? `정상 ${pct(hit.p.benign)}` : `${typeTag(lead(hit))} ${pct(hit.p[lead(hit)])}`;
  // 확률 표: 판정한 줄과 앞뒤 한 줄만(판정이 없으면 마지막 세 줄) 보이고, 전체는 접어 둔다
  const near = di < 0 ? c.checks.slice(-3) : c.checks.slice(Math.max(0, di - 1), di + 2);
  const probTable = (rows) => `
    <table class="probs">
      <thead><tr><th>확인 시점</th>${PROB_COLS.map(([k, l]) => `<th class="num type-${k}">${l}</th>`).join("")}</tr></thead>
      <tbody>${rows.map((ch) => `
        <tr class="${ch === hit ? "decided" : ""}">
          <td>${ch.padded ? "연결 종료 시" : `${ch.k}번째`}</td>
          ${PROB_COLS.map(([k]) => `<td class="num ${ch.p[k] === Math.max(...Object.values(ch.p)) ? "max" : ""}">${pct(ch.p[k])}</td>`).join("")}
        </tr>`).join("")}</tbody>
    </table>`;
  // 흐름 막대: 확률이 거의 변하지 않는 연결(같은 막대만 늘어섬)에서는 그리지 않는다
  const leads = c.checks.map((ch) => ch.p[lead(ch)]);
  const flat = Math.max(...leads) - Math.min(...leads) < 0.01;
  $("detail-body").innerHTML = `
    <h3 class="detail-title" id="detail-title">${badge(c.status)} ${typeTag(c.type) || (c.status === "hold" ? `<span>${HOLD_REASON[c.reason]}</span>` : "")}</h3>
    <dl class="facts">
      <dt>클라이언트</dt><dd class="mono">${ep(c.client, "client")}</dd>
      <dt>서버</dt><dd class="mono">${ep(c.server, "server")}</dd>
      <dt>판정 시점</dt><dd>${decidedLine}</dd>
      ${probLine ? `<dt>판정 시 확률</dt><dd>${probLine}</dd>` : ""}
      ${c.reason ? `<dt>보류 이유</dt><dd>${HOLD_HINT[c.reason]}</dd>` : ""}
      ${c.payload_packets != null ? `<dt>데이터 패킷</dt><dd>${c.payload_packets}개 · 연결 길이 ${c.duration}초</dd>` : ""}
    </dl>
    ${packetBars(c)}
    ${c.checks.length ? `
    ${flat ? "" : `<div class="flow" aria-hidden="true">
      <span class="flow-label">공격 확률 흐름 · 아래 숫자는 데이터 패킷 순번, 색은 그 시점에 가장 높은 공격 유형</span>
      <div class="flow-bars">${c.checks.map((ch, i) => {
        const t = lead(ch);
        return `<span class="type-${t} ${ch === hit ? "hit" : di >= 0 && i > di ? "after" : ""}" style="--a:${ch.p[t]}" title="${ch.padded ? "연결 종료 시" : `${ch.k}번째`} ${pct(ch.p[t])}"></span>`;
      }).join("")}</div>
      <div class="flow-axis">${c.checks.map((ch) => `<span class="${ch === hit ? "hit" : ""}">${ch.padded ? "끝" : ch.k}</span>`).join("")}</div>
    </div>`}
    <h4>확인 시점별 확률</h4>
    ${probTable(near)}
    <p class="note">${hit ? "표시된 행이 판정한 시점이고, " : ""}굵은 값이 그 시점에 가장 높은 확률입니다.</p>
    ${c.checks.length > near.length ? `<details class="more-checks"><summary>확인 시점 ${c.checks.length}개 모두 보기</summary>${probTable(c.checks)}</details>` : ""}` : `<p class="note">확률을 계산하지 않은 연결입니다.</p>`}`;
  $("detail").hidden = false;
  document.body.classList.add("detail-open");
}

// 모델이 본 데이터 패킷: 위쪽 = 클라이언트→서버(보냄), 아래쪽 = 서버→클라이언트(받음), 높이는 길이(제곱근 눈금)
function packetBars(c) {
  if (!c.seq?.length) return "";
  const max = Math.max(...c.seq.map(Math.abs), 1);
  const cut = c.status === "hold" ? c.seq.length : c.padded ? c.seq.length : c.decided_k;
  const hitK = c.decided_k != null && !c.padded ? c.decided_k : 0;   // 판정한 순번(숫자를 굵게)
  const bar = (v, i) => {
    const h = Math.max(2, Math.round(Math.sqrt(Math.abs(v) / max) * 40));
    const used = i < cut;
    return `<span class="pk ${v > 0 ? "out" : "in"} ${used ? "" : "after"}" title="${i + 1}번째 · ${v > 0 ? "보냄" : "받음"} ${Math.abs(v)}바이트"><i style="height:${h}px"></i></span>`;
  };
  return `
    <div class="packets">
      <div class="pk-head"><span>모델이 본 데이터 패킷${hitK ? ` · ${hitK}번째에서 판정` : c.padded ? " · 연결 종료 시 판정" : ""}</span><span class="pk-legend"><i class="out"></i>보냄 <i class="in"></i>받음</span></div>
      <div class="pk-bars">${c.seq.map(bar).join("")}</div>
      <div class="pk-axis">${c.seq.map((_, i) => `<span class="${i + 1 === hitK ? "hit" : ""}">${i + 1}</span>`).join("")}</div>
    </div>`;
}

function closeDetail() {
  openId = null;
  $("detail").hidden = true;
  document.body.classList.remove("detail-open");
  document.querySelectorAll("tr.open").forEach((tr) => tr.classList.remove("open"));
}
$("detail-close").addEventListener("click", closeDetail);
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && document.body.classList.contains("menu-open")) return closeMenu();
  if ($("detail").hidden) return;
  if (e.key === "Escape") return closeDetail();
  if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
  const at = document.activeElement;
  if (at && at !== document.body && !at.closest("tbody")) return;  // select·패널 스크롤의 화살표는 그대로 둔다
  const i = list.findIndex((c) => c.id === openId);
  const j = i + (e.key === "ArrowDown" ? 1 : -1);
  if (i < 0 || !list[j]) return;
  e.preventDefault();
  const view = $("view-hold").hidden ? "conns" : "hold";
  const pageOfJ = Math.floor(j / PAGE) + 1;
  const pk = view === "hold" ? "hold" : "home";
  if (pageOfJ !== pages[pk]) { pages[pk] = pageOfJ; view === "hold" ? renderHold() : renderHomeRows(); }
  openDetail(list[j].id);
  const row = document.querySelector(`#view-${view} tr[data-id="${list[j].id}"]`);
  row?.scrollIntoView({ block: "nearest" });
  if (at?.closest("tbody")) row?.focus();
});

showView(location.hash.slice(1) || "home");
