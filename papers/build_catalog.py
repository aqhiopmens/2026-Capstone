"""2단계: OpenAlex 검색 -> papers/catalog.csv 등. 재실행하면 처음부터 다시 만든다."""
import csv, difflib, json, math, re, sys, time, urllib.parse, urllib.request
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).parent
API = "https://api.openalex.org/works"
SEL = "id,doi,title,authorships,publication_year,primary_location,cited_by_count,open_access,abstract_inverted_index,type"
FILT = "from_publication_date:2018-01-01,to_publication_date:2026-12-31,type:article|preprint"

# (축, 질의, early 질의 여부)
QUERIES = [
    ("B", "shortcut learning encrypted traffic classification", 0),
    ("B", "temporal drift concept drift network intrusion detection evaluation", 0),
    ("B", "cross-dataset generalization encrypted traffic classifier", 0),
    ("B", "dataset bias artifacts network intrusion detection dataset flaws", 0),
    ("B", "data leakage flow split evaluation traffic classification pitfalls", 0),
    ("B", "TLS handshake feature dependence server-specific bias", 0),
    ("B", "unseen server generalization malicious TLS detection", 1),
    ("B", "leave-one-server-out OR leave-one-victim-out network intrusion", 0),
    ("C", "open-set recognition encrypted traffic classification", 0),
    ("C", "zero-day unknown encrypted malicious traffic detection", 0),
    ("C", "out-of-distribution detection network traffic", 0),
    ("C", "few-shot learning encrypted traffic classification", 0),
    ("C", "active learning network traffic classification labeling budget", 0),
    ("C", "retrieval-based OR nearest neighbor encrypted traffic classification", 0),
    ("C", "early detection first N packets malicious encrypted flow unseen", 1),
    ("C", "domain adaptation encrypted traffic new network environment", 0),
    ("E", "early classification first packets encrypted traffic generalization to unseen servers", 1),
    ("E", "first N packets malicious TLS flow detection cross-network evaluation", 1),
    ("E", "early-stage encrypted malware detection leave-one-server-out cross-site", 1),
    ("E", "per-victim OR per-host split evaluation intrusion detection early packets", 1),
]

# 시드: (표시용 제목, 제1저자 성, 연도, 축)  -- 검색 출발점일 뿐, 검증된 것만 카탈로그에 넣는다
SEEDS = [
    ("Dos and Don'ts of Machine Learning in Computer Security", "Arp", 2022, "B"),
    ("TESSERACT: Eliminating Experimental Bias in Malware Classification across Space and Time", "Pendlebury", 2019, "B"),
    ("Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study", "Engelen", 2021, "B"),
    ("Error Prevalence in NIDS datasets: A Case Study on CIC-IDS-2017 and CSE-CIC-IDS-2018", "Engelen", 2022, "B"),
    ("Bad Design Smells in Benchmark NIDS Datasets", "Flood", 2024, "B"),
    ("Deep Learning for Encrypted Traffic Classification: An Overview", "Rezaei", 2019, "B"),
    ("Mobile Encrypted Traffic Classification Using Deep Learning: Experimental Evaluation, Lessons Learned, and Challenges", "Aceto", 2019, "B"),
    ("New Directions in Automated Traffic Analysis", "Holland", 2021, "B"),
    ("Kitsune: An Ensemble of Autoencoders for Online Network Intrusion Detection", "Mirsky", 2018, "C"),
    ("Realtime Robust Malicious Traffic Detection via Frequency Domain Analysis", "Fu", 2021, "C"),
    ("Detecting Unknown Encrypted Malicious Traffic in Real Time via Flow Interaction Graph Analysis", "Fu", 2023, "C"),
    ("Detecting and Explaining Concept Drift Samples for Security Applications", "Yang", 2021, "C"),
    ("How to Achieve High Classification Accuracy with Just a Few Labels: A Semi-supervised Approach Using Sampled Packets", "Rezaei", 2018, "C"),
    ("Triplet Fingerprinting: More Practical and Portable Website Fingerprinting with N-shot Learning", "Sirinam", 2019, "C"),
    ("Active Learning for Network Traffic Classification: A Technical Study", "Shahraki", 2022, "C"),
    ("ET-BERT: A Contextualized Datagram Representation with Pre-training Transformers for Encrypted Traffic Classification", "Lin", 2022, "C"),
    ("FlowPrint: Semi-Supervised Mobile-App Fingerprinting on Encrypted Network Traffic", "van Ede", 2020, "C"),
]
# 데이터셋 원논문
DATASETS = [
    ("HIKARI-2021", "Generating Network Intrusion Detection Dataset Based on Real and Encrypted Synthetic Attack Traffic", "Ferriyan", 2021),
    ("Malicious_TLS", "BoAu: Malicious traffic detection with noise labels based on boundary augmentation", "Yuan", 2023),
]
# 제목 검색이 안 잡혀 키워드·Crossref로 DOI를 찾은 뒤 OpenAlex DOI 조회로 확인한 논문 (축)
BY_DOI = [("10.1016/j.cose.2023.103300", "B"), ("10.1145/3643456", "B"), ("10.1007/s11263-024-02117-4", "C")]
CLASSIC_DOI = {"Anderson": "10.1145/3097983.3098163"}
# 2018년 이전 고전 (카탈로그 제외, need_cite.csv)
CLASSICS = [
    ("Machine Learning for Encrypted Malware Traffic Classification: Accounting for Noisy Labels and Non-Stationarity", "Anderson", 2017),
    ("Early application identification", "Bernaille", 2006),
    ("A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks", "Hendrycks", 2017),
    ("Transcend: Detecting Concept Drift in Malware Classification Models", "Jordaney", 2017),
]

EARLY_RE = re.compile(r"first (few |\d+ |n |k )?packets|first (few |\d+ )?(\w+ )?packets|early[- ](stage |phase )?(detection|classification|identification|traffic)|initial packets|early-stage|first n packets|early classification", re.I)
MUST_RE = re.compile(r"traffic|network|flow|packet|\bTLS\b|intrusion|encrypted|malware|\bssl\b", re.I)
TOPIC = {
    "B": [r"shortcut", r"drift|temporal|time", r"cross-dataset|generaliz", r"bias|artifact|flaw|leak", r"pitfall|evaluat|benchmark", r"encrypted|TLS"],
    "C": [r"open[- ]set|unknown|zero-day|novel", r"out-of-distribution|\bOOD\b", r"few-shot|few labels|semi-supervised|active learning", r"retrieval|nearest neighbo|prototyp", r"early|first \w* ?packets", r"encrypted|TLS"],
}
CALLS = 0


def get(params):
    global CALLS
    url = API + "?" + urllib.parse.urlencode(params, safe=":,|")
    for t in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "capstone-lit-review"}), timeout=60) as r:
                CALLS += 1
                time.sleep(0.4)
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code == 403:
                print("RATE/BUDGET", e.code, e.read()[:300], file=sys.stderr)
                raise SystemExit(2)
            time.sleep(2)
        except Exception:
            time.sleep(2)
    return {"results": [], "meta": {"count": 0}}


def abstract(w):
    inv = w.get("abstract_inverted_index")
    if not inv:
        return ""
    pos = {}
    for word, idx in inv.items():
        for i in idx:
            pos[i] = word
    return " ".join(pos[i] for i in sorted(pos))


def rec(w):
    doi = (w.get("doi") or "").replace("https://doi.org/", "").lower()
    loc = w.get("primary_location") or {}
    src = (loc.get("source") or {}).get("display_name") or ""
    au = [a["author"]["display_name"] for a in w.get("authorships", [])]
    oa = (w.get("open_access") or {})
    return dict(oa_id=w["id"].split("/")[-1], title=(w.get("title") or "").strip(), authors="; ".join(au[:6]) + (" 외" if len(au) > 6 else ""),
                first=(au[0].split()[-1] if au else ""), year=w.get("publication_year"), venue=src, doi=doi,
                url=("https://doi.org/" + doi) if doi else w["id"], cites=w.get("cited_by_count", 0),
                oa_pdf=oa.get("oa_url") or "", type=w.get("type"), abs=abstract(w))


def norm(t):
    return re.sub(r"[^a-z0-9]", "", t.lower())


def find_title(title, first, year, slack=1, mn=None, mx=None):
    d = get({"filter": "title.search:" + re.sub(r"[,:|]", " ", title)[:150], "per-page": 5, "select": SEL})
    best = None
    for w in d.get("results", []):
        r = rec(w)
        s = difflib.SequenceMatcher(None, norm(r["title"]), norm(title)).ratio()
        if s >= 0.85 and r["doi"] and (not first or first.lower() in r["authors"].lower()) and abs((r["year"] or 0) - year) <= slack + 1:
            if not best or s > best[0]:
                best = (s, r)
    return best[1] if best else None


# 1) 질의
pool = {}
log = []
for axis, q, early_q in QUERIES:
    d = get({"search": q, "filter": FILT, "per-page": 25, "select": SEL})
    res = d.get("results", [])
    kept = 0
    for rank, w in enumerate(res):
        r = rec(w)
        if not r["doi"]:
            continue
        text = r["title"] + " " + r["abs"]
        if not MUST_RE.search(text):
            continue
        key = r["doi"]
        p = pool.setdefault(key, dict(r, axes=defaultdict(int), queries=[], early_q=0, seed=""))
        p["axes"][axis if axis != "E" else "B"] += 1
        p["queries"].append(q)
        p["early_q"] |= early_q
        kept += 1
    log.append((axis, q, d.get("meta", {}).get("count", 0), len(res), kept))

# 2) 시드·데이터셋 검증
unverified, ds_out = [], []
for title, first, year, axis in SEEDS:
    r = find_title(title, first, year)
    if r:
        p = pool.setdefault(r["doi"], dict(r, axes=defaultdict(int), queries=[], early_q=0, seed=""))
        p["axes"][axis] += 2
        p["seed"] = "seed"
    else:
        unverified.append((title, first, year, axis, "OpenAlex 제목·제1저자 일치 없음"))
def find_doi(doi):
    w = get({"filter": "doi:" + doi, "per-page": 1, "select": SEL}).get("results")
    return rec(w[0]) if w else None


for doi, axis in BY_DOI:
    r = find_doi(doi)
    if r:
        p = pool.setdefault(r["doi"], dict(r, axes=defaultdict(int), queries=[], early_q=0, seed=""))
        p["axes"][axis] += 2
        p["seed"] = "seed"
    else:
        unverified.append((doi, "", 0, axis, "OpenAlex DOI 조회 실패"))
for name, title, first, year in DATASETS:
    ds_out.append((name, find_title(title, first, year) or find_doi({"Malicious_TLS": "10.1016/j.cose.2023.103300"}.get(name, "x"))))
classics = []
for title, first, year in CLASSICS:
    r = find_title(title, first, year, slack=0)
    if not r and first in CLASSIC_DOI:
        r = find_doi(CLASSIC_DOI[first])
    classics.append((title, first, year, r))

# 3) 점수·분류
rows = []
for doi, p in pool.items():
    text = p["title"] + " " + p["abs"]
    axis = max(p["axes"], key=p["axes"].get)
    both = len(p["axes"]) > 1
    topic = sum(1 for pat in TOPIC[axis] if re.search(pat, text, re.I))
    hits = sum(p["axes"].values())
    em = bool(EARLY_RE.search(text))
    early = "Y" if (p["early_q"] or em) else "N"
    ebasis = "질의+본문" if p["early_q"] and em else "본문" if em else "질의" if p["early_q"] else ""
    score = topic + hits + (3 if p["seed"] else 0) + min(math.log10(p["cites"] + 1), 3)
    rel = 3 if topic >= 4 or (topic >= 3 and hits >= 2) else 2 if topic >= 2 else 1
    note = f"auto relevance(주제어 {topic}/6, 질의 적중 {hits})" + ("; 시드" if p["seed"] else "") + ("; 두 축 모두 적중" if both else "") + ("; 초록 없음" if not p["abs"] else "")
    if ebasis:
        note += f"; early근거={ebasis}"
    rows.append(dict(p, axis=axis, early=early, score=score, relevance=rel, note=note))
rows.sort(key=lambda r: (r["axis"], -r["score"]))
cnt = defaultdict(int)
for r in rows:
    cnt[r["axis"]] += 1
    r["rank"] = cnt[r["axis"]]
    if r["rank"] <= 20:
        r["note"] += f"; TOP20-{r['axis']} #{r['rank']}"

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def doi_ok(doi):  # doi.org가 등록된 DOI에 302를 주면 열리는 것으로 본다 (출판사 봇 차단 영향 없음)
    try:
        urllib.request.build_opener(_NoRedirect).open(urllib.request.Request("https://doi.org/" + doi, method="HEAD", headers={"User-Agent": "capstone-lit-review"}), timeout=30)
        return True
    except urllib.error.HTTPError as e:
        return e.code in (301, 302, 303, 307, 308)
    except Exception:
        return False


for r in rows:
    if r["rank"] <= 20:
        r["note"] += "; doi.org " + ("확인" if doi_ok(r["doi"]) else "실패")

cols = ["id", "axis", "title", "authors", "year", "venue", "doi", "url", "citation_count", "open_access_pdf_url", "downloaded", "file_path", "relevance", "early", "note"]
with open(OUT / "catalog.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(cols)
    for i, r in enumerate(rows, 1):
        w.writerow([f"{r['axis']}{r['rank']:03d}", r["axis"], r["title"], r["authors"], r["year"], r["venue"], r["doi"], r["url"], r["cites"], r["oa_pdf"], "N", "", r["relevance"], r["early"], r["note"]])
with open(OUT / "unverified_seeds.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(["title", "first_author", "year", "axis", "reason"]); w.writerows(unverified)
with open(OUT / "need_cite.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(["title", "first_author", "year", "doi", "venue", "verified", "reason"])
    for t, fa, y, r in classics:
        w.writerow([r["title"] if r else t, fa, y, r["doi"] if r else "", r["venue"] if r else "", "Y" if r else "N", "2018 이전 고전, 카탈로그 제외, 인용 후보"])
with open(OUT / "datasets_verified.json", "w", encoding="utf-8") as f:
    json.dump({n: ({k: r[k] for k in ("title", "authors", "year", "venue", "doi", "url", "cites")} if r else None) for n, r in ds_out}, f, ensure_ascii=False, indent=1)
with open(OUT / "search_log.md", "w", encoding="utf-8") as f:
    f.write("# 검색 로그\n\n- 소스: OpenAlex `/works?search=`, 필터 2018~2026, type=article|preprint, 질질당 상위 25건\n- DOI 없는 항목과 교통·네트워크·암호화 관련어가 제목·초록에 없는 항목은 제외\n- 축 E = 조기·미확인 서버 확인용 질의(축 B 쪽으로 집계, early=Y)\n\n| 축 | 질의 | OpenAlex 전체 결과 | 받은 수 | DOI·관련어 통과 |\n|---|---|---|---|---|\n".replace("질질당", "질의당"))
    for a, q, c, n, k in log:
        f.write(f"| {a} | {q} | {c} | {n} | {k} |\n")
    f.write(f"\n- 중복 제거 후 카탈로그 {len(rows)}편 (B {cnt['B']}, C {cnt['C']}), early=Y {sum(r['early']=='Y' for r in rows)}편\n- 시드 검증: {len(SEEDS)-len(unverified)}/{len(SEEDS)}편 확인, 미확인 {len(unverified)}편\n- API 호출 {CALLS}회\n")
print("rows", len(rows), dict(cnt), "unverified", len(unverified), "calls", CALLS)
