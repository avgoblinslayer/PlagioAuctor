import io, re, hashlib, zipfile, time, base64, os
import xml.etree.ElementTree as ET
from urllib.parse import urlparse
import streamlit as st
import pandas as pd
import numpy as np
import requests
import pa_engine as pae
from bs4 import BeautifulSoup

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOGO_PATH = os.path.join(BASE_DIR, "assets", "logo.png")

def _logo_data_uri(path):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return "data:image/png;base64," + base64.b64encode(f.read()).decode()
    return ""

_LOGO_URI = _logo_data_uri(LOGO_PATH)

st.set_page_config(
    page_title="Plagio Auctor — Controllo Plagio Tesi",
    page_icon=LOGO_PATH if os.path.exists(LOGO_PATH) else "🛡️",
    layout="wide",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

.stApp {
    background-color: #F8F9FA;
    color: #334155;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}
h1, h2, h3 {
    font-family: 'Playfair Display', Georgia, serif !important;
    color: #1A2B4C !important;
    letter-spacing: 0.01em;
}
[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}
.stButton > button[kind="primary"] {
    background-color: #1A2B4C !important;
    color: #FFFFFF !important;
    border: 1px solid #1A2B4C !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 0.55rem 1.2rem !important;
}
.stButton > button[kind="primary"]:hover {
    background-color: #C59B27 !important;
    border-color: #C59B27 !important;
    color: #FFFFFF !important;
}
[data-testid="stMetric"] {
    background: #FFFFFF;
    padding: 16px 18px;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
    border-top: 3px solid #C59B27;
    box-shadow: 0 2px 6px rgba(26,43,76,0.06);
}
[data-testid="stMetricValue"] {
    color: #1A2B4C !important;
    font-family: 'Playfair Display', Georgia, serif !important;
}
[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
}
.pa-header {
    display: flex;
    align-items: center;
    gap: 20px;
    background: #FFFFFF;
    padding: 18px 24px;
    border-radius: 14px;
    border: 1px solid #E2E8F0;
    border-left: 6px solid #1A2B4C;
    box-shadow: 0 2px 8px rgba(26,43,76,0.06);
    margin-bottom: 18px;
}
.pa-header img {
    width: 84px;
    height: 84px;
    object-fit: contain;
}
.pa-title {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 2rem;
    font-weight: 700;
    color: #1A2B4C;
    margin: 0;
    line-height: 1.1;
}
.pa-sub {
    font-family: 'Inter', sans-serif;
    font-size: 0.82rem;
    color: #C59B27;
    font-weight: 600;
    letter-spacing: 0.14em;
    margin-top: 6px;
    text-transform: uppercase;
}
.pa-tag {
    font-family: 'Inter', sans-serif;
    font-size: 0.82rem;
    color: #64748B;
    margin-top: 4px;
}
</style>
""", unsafe_allow_html=True)

if _LOGO_URI:
    st.markdown(f"""
    <div class="pa-header">
        <img src="{_LOGO_URI}" alt="Plagio Auctor Logo"/>
        <div>
            <div class="pa-title">PLAGIO AUCTOR</div>
            <div class="pa-sub">Controllo Plagio Tesi · Student Plagiarism Checker</div>
            <div class="pa-tag">Analisi strutturale, accademica, euristica IA e ricerca web</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
else:
    st.title("PLAGIO AUCTOR")
    st.caption("Controllo Plagio Tesi · Student Plagiarism Checker")

try:
    from ddgs import DDGS
    HAS_DDGS = True
except Exception:
    try:
        from duckduckgo_search import DDGS
        HAS_DDGS = True
    except Exception:
        HAS_DDGS = False

MODEL_EN = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_ML = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

@st.cache_resource
def load_model(name):
    return None

def extract_text(name, data):
    ext = name.lower().rsplit(".", 1)[-1]
    if ext == "pdf":
        from pypdf import PdfReader
        r = PdfReader(io.BytesIO(data))
        return "\n".join((p.extract_text() or "") for p in r.pages)
    if ext == "docx":
        paras = []
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for n in z.namelist():
                if n.startswith("word/") and n.endswith(".xml") and any(k in n for k in ["document","header","footer","footnotes","endnotes"]):
                    try:
                        root = ET.fromstring(z.read(n))
                        for p in root.iter():
                            if p.tag.endswith("}p"):
                                runs = [el.text for el in p.iter() if el.tag.endswith("}t") and el.text]
                                if runs:
                                    paras.append("".join(runs))
                    except Exception:
                        pass
        return "\n".join(paras)
    return data.decode("utf-8", errors="ignore")

def tokenize(text):
    return re.findall(r"[0-9a-zàèéìòù']+", text.lower())

def winnow(tokens, k=5, w=3):
    if len(tokens) < k:
        return set()
    grams = [" ".join(tokens[i:i+k]) for i in range(len(tokens)-k+1)]
    hs = [hashlib.blake2b(g.encode(), digest_size=8).digest() for g in grams]
    fp = set()
    for i in range(len(hs)-w+1):
        fp.add(min(hs[i:i+w]))
    return fp

def struct_score_fp(fp_a, fp_b):
    if not fp_a or not fp_b:
        return 0.0
    return len(fp_a & fp_b) / max(1, min(len(fp_a), len(fp_b)))

def struct_score(text_a, text_b):
    return struct_score_fp(winnow(tokenize(text_a)), winnow(tokenize(text_b)))

STOP = set("il lo la i gli le un uno una di a da in con su per tra fra e ed o od ma se che non del della dei delle al alla ai alle nel nella nei nelle come più anche questo questa questi queste sono essere stato stata stati state ha hanno".split())

BIBLIO_RE = re.compile(r"(?i)(\bdoi\s*:\s*10\.|\bpmid\b|\bpubmed\b|\bissn\b|\bisbn\b|https?://|www\.)")
CIT_RE = re.compile(r"\s*[\(\[]\d+(?:\s*[-–,;]\s*\d+)*[\)\]]")
HEADING_RE = re.compile(r"(?i)^(capitolo|sezione|paragrafo|appendice|tabella|figura)\s+\d+")
REF_SEC_RE = re.compile(r"(?im)^\s*(bibliografia|riferimenti(?:\s+bibliografici)?|references|opere\s+citate|sitografia)\s*$")

BLOCKED_DOMAINS = (
    "reverso.net", "linguee.", "wordreference.", "treccani.it",
    "glosbe.com", "deepl.com", "translate.google", "dict.leo.org",
    "bab.la", "dictionary.cambridge.org", "thesaurus.com", "sinonimi.",
)

def is_blocked_domain(url):
    u = (url or "").lower()
    return any(b in u for b in BLOCKED_DOMAINS)

def strip_bibliography(text):
    m = REF_SEC_RE.search(text)
    if m:
        return text[:m.start()], True
    return text, False

def clean_chunk(chunk):
    return re.sub(r"\s+", " ", CIT_RE.sub("", chunk)).strip()

def is_valid_chunk(cleaned):
    if len(cleaned) < 70:
        return False
    if BIBLIO_RE.search(cleaned):
        return False
    if HEADING_RE.match(cleaned):
        return False
    letters = [c for c in cleaned if c.isalpha()]
    if not letters:
        return False
    if sum(1 for c in letters if c.isupper()) / len(letters) > 0.55:
        return False
    first_alpha = next((c for c in cleaned if c.isalpha()), "")
    if first_alpha and first_alpha.islower():
        return False
    content_words = [w for w in tokenize(cleaned) if len(w) > 3 and w not in STOP]
    if len(content_words) < 8:
        return False
    return True

def split_chunks(text, min_len=70, max_len=220, apply_filters=True):
    parts = re.split(r"(?<=[.!?;])\s+|\n+", text)
    out, filtered_out = [], 0
    for p in parts:
        p = re.sub(r"\s+", " ", p).strip()
        if len(p) < 30:
            continue
        cand = clean_chunk(p) if apply_filters else p
        if len(cand) <= max_len:
            pieces = [cand]
        else:
            words, cur, pieces = cand.split(), [], []
            for wd in words:
                if len(" ".join(cur + [wd])) > max_len and cur:
                    pieces.append(" ".join(cur)); cur = [wd]
                else:
                    cur.append(wd)
            if cur: pieces.append(" ".join(cur))
        for piece in pieces:
            piece = piece.strip()
            if apply_filters:
                if not is_valid_chunk(piece):
                    filtered_out += 1
                    continue
            elif len(piece) < min_len:
                continue
            out.append(piece)
    seen, uniq = set(), []
    for c in out:
        key = c.lower()[:80]
        if key not in seen:
            seen.add(key); uniq.append(c)
    return uniq, filtered_out

def keyword_query(chunk, max_words=12):
    words = [w for w in tokenize(chunk) if len(w) > 3 and w not in STOP]
    return " ".join(words[:max_words])

def count_quotes(text):
    return re.findall(r'["“«][^"”»]{20,}["”»]', text)

def jaccard(a, b):
    if not a or not b: return 0.0
    return len(a & b) / len(a | b)

def select_queries(chunks, target_n, dedup=True):
    if not chunks: return []
    if target_n >= len(chunks) or target_n <= 0:
        base = chunks[:]
    else:
        idxs = np.linspace(0, len(chunks)-1, target_n, dtype=int)
        base = [chunks[i] for i in sorted(set(idxs))]
    if not dedup:
        return base
    selected, sel_sets = [], []
    for c in base:
        toks = {w for w in tokenize(c) if len(w) > 3 and w not in STOP}
        if any(jaccard(toks, s) > 0.7 for s in sel_sets):
            continue
        selected.append(c); sel_sets.append(toks)
    return selected

def get_domain(url):
    try:
        net = urlparse(url).netloc.lower()
        if net:
            return re.sub(r"^www\.", "", net)
        if "doi.org" in (url or "").lower():
            return "doi.org"
        return (url or "")[:30]
    except Exception:
        return ""

UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"}

def bing_html(query, max_results=5):
    out = []
    try:
        r = requests.get("https://www.bing.com/search", params={"q": query, "count": max_results}, headers=UA, timeout=15)
        soup = BeautifulSoup(r.text, "html.parser")
        for li in soup.select("li.b_algo"):
            a = li.select_one("h2 a")
            sn = li.select_one(".b_caption p") or li.select_one("p")
            if a and a.get("href"):
                out.append({"title": a.get_text(" ", strip=True), "link": a["href"], "snippet": sn.get_text(" ", strip=True) if sn else "", "fonte": "web"})
            if len(out) >= max_results: break
    except Exception:
        pass
    return out

def ddg_lite(query, max_results=5):
    out = []
    try:
        r = requests.post("https://lite.duckduckgo.com/lite/", data={"q": query}, headers=UA, timeout=15)
        soup = BeautifulSoup(r.text, "html.parser")
        for a in soup.select("a.result-link"):
            href = a.get("href", "")
            tr = a.find_parent("tr")
            sn = ""
            if tr:
                nxt = tr.find_next_sibling("tr")
                if nxt:
                    sn_td = nxt.select_one("td.result-snippet")
                    sn = sn_td.get_text(" ", strip=True) if sn_td else nxt.get_text(" ", strip=True)
            if href:
                out.append({"title": a.get_text(" ", strip=True), "link": href, "snippet": sn, "fonte": "web"})
            if len(out) >= max_results: break
    except Exception:
        pass
    return out

def ddg_html(query, max_results=5):
    out = []
    try:
        r = requests.post("https://html.duckduckgo.com/html/", data={"q": query}, headers=UA, timeout=15)
        soup = BeautifulSoup(r.text, "html.parser")
        for div in soup.select(".result"):
            a = div.select_one(".result__a")
            sn = div.select_one(".result__snippet")
            if a and a.get("href"):
                out.append({"title": a.get_text(" ", strip=True), "link": a["href"], "snippet": sn.get_text(" ", strip=True) if sn else "", "fonte": "web"})
            if len(out) >= max_results: break
    except Exception:
        pass
    return out

def web_search(query, max_results=5, apply_filters=True):
    q = keyword_query(query) or re.sub(r'["“”«»]', "", query)[:120]
    if not q: return [], "query vuota", 0
    errs, blocked = [], 0
    raw, engine = [], ""
    if HAS_DDGS:
        try:
            with DDGS() as ddgs:
                res = list(ddgs.text(q, max_results=max_results * 2 if apply_filters else max_results))
                if res:
                    raw = [{"title": r.get("title",""), "link": r.get("href") or r.get("url",""), "snippet": r.get("body") or r.get("snippet",""), "fonte": "web"} for r in res]
                    engine = "ddgs"
        except Exception as e:
            errs.append(f"ddgs:{e}")
    if not raw:
        for fn, name in [(ddg_html,"ddg_html"), (bing_html,"bing"), (ddg_lite,"ddg_lite")]:
            res = fn(q, max_results * 2 if apply_filters else max_results)
            if res:
                raw, engine = res, name
                break
            errs.append(f"{name}:vuoto")
    if apply_filters:
        filtered = []
        for r in raw:
            if is_blocked_domain(r.get("link", "")):
                blocked += 1
                continue
            filtered.append(r)
        raw = filtered
    return raw[:max_results], (engine or "; ".join(errs)), blocked

def fetch_page_text(url, limit=6000, apply_filters=True):
    u = (url or "").lower()
    if apply_filters and is_blocked_domain(u):
        return ""
    if any(x in u for x in ["doi.org", "openalex.org", "crossref.org", "semanticscholar.org"]):
        return ""
    try:
        r = requests.get(url, headers=UA, timeout=7)
        if r.status_code == 200 and "text" in r.headers.get("content-type", ""):
            soup = BeautifulSoup(r.text, "html.parser")
            for t in soup(["script","style","nav","footer","header"]): t.decompose()
            return re.sub(r"\s+", " ", soup.get_text(" ", strip=True))[:limit]
    except Exception:
        pass
    return ""

@st.cache_data(ttl=3600, show_spinner=False)
def cached_web_search(query, max_results, apply_filters):
    return web_search(query, max_results, apply_filters)

@st.cache_data(ttl=3600, show_spinner=False)
def cached_fetch(url, apply_filters):
    return fetch_page_text(url, apply_filters=apply_filters)

def _bow_vec(text, dim=512):
    toks = [w for w in tokenize(text) if len(w) > 2 and w not in STOP]
    v = np.zeros(dim, dtype=float)
    for t in toks:
        h = int(hashlib.md5(t.encode()).hexdigest()[:8], 16) % dim
        v[h] += 1.0
    n = np.linalg.norm(v)
    return v / n if n else v

def sem_scores(models, chunk, candidates):
    cands = [c for c in candidates if c and len(c) > 20]
    out = {"en": (0.0, ""), "ml": (0.0, "")}
    if not cands:
        return out
    vc = _bow_vec(chunk)
    best_s, best_c = 0.0, ""
    for c in cands:
        s = float(np.dot(vc, _bow_vec(c)))
        if s > best_s:
            best_s, best_c = s, c
    out["en"] = (best_s, best_c)
    out["ml"] = (best_s, best_c)
    return out

st.sidebar.header("Impostazioni")
use_filters = st.sidebar.checkbox("Filtri anti-falso-positivo", value=True)
primary = st.sidebar.radio("Modello per il verdetto", ["Multilingue (IT)", "MiniLM (EN)"], index=0)
primary_key = "ml" if primary.startswith("Multilingue") else "en"
soglia_sem = st.sidebar.slider("Soglia affinità concettuale", 0.25, 0.85, 0.50, 0.01)
soglia_paraf = st.sidebar.slider("Soglia parafrasi stretta", 0.60, 0.95, 0.75, 0.01)
soglia_str = st.sidebar.slider("Soglia copia strutturale (%)", 5, 50, 15)
tutte = st.sidebar.checkbox("Cerca tutte le frasi idonee (può richiedere tempo)", value=False)
max_queries = st.sidebar.slider("Frasi da cercare sul web (se non tutte)", 10, 300, 50, 10)
max_sources = st.sidebar.slider("Risultati web per frase", 2, 5, 3)
dedup = st.sidebar.checkbox("Deduplica frasi molto simili prima della ricerca", value=True)
usa_accademici = st.sidebar.checkbox("Cerca anche in database accademici (OpenAlex, CrossRef)", value=True)
usa_s2 = st.sidebar.checkbox("Includi Semantic Scholar (prime 5 frasi)", value=False)
max_acc = st.sidebar.slider("Max frasi per ricerca accademica", 5, 50, 20, 5)
email_polite = st.sidebar.text_input("Email polite pool CrossRef/OpenAlex (opzionale)", "")
st.sidebar.caption(f"Motore web: {'ddgs' if HAS_DDGS else 'fallback Bing/DDG'}")

uploaded = st.file_uploader("Carica il documento (DOCX, PDF, TXT, MD)", type=["docx","pdf","txt","md"])
pasted = st.text_area("…oppure incolla il testo", height=100)

text, doc_name = "", "documento"
if uploaded:
    try:
        text = extract_text(uploaded.name, uploaded.getvalue()); doc_name = uploaded.name
    except Exception as e:
        st.error(f"Errore lettura file: {e}")
elif pasted.strip():
    text = pasted; doc_name = "testo_incollato"

if text:
    st.caption(f"Testo estratto da **{doc_name}**: {len(text)} caratteri")

if st.button("🚀 Avvia analisi completa", type="primary", disabled=not text.strip()):
    work_text, biblio_cut = (strip_bibliography(text) if use_filters else (text, False))
    quotes = count_quotes(work_text)
    chunks, filtered_chunks = split_chunks(work_text, apply_filters=use_filters)
    target = len(chunks) if tutte else min(max_queries, len(chunks))
    queries = select_queries(chunks, target, dedup=dedup)

    ai_info = pae.ai_heuristic_score(work_text)

    models = {}
    for key, name in [("en", MODEL_EN), ("ml", MODEL_ML)]:
        try:
            models[key] = load_model(name)
        except Exception as e:
            models[key] = None

    records = []
    corpus = {}
    debug = {"chunks": len(chunks), "filtered_chunks": filtered_chunks, "queries": len(queries),
             "web_res": 0, "academic_res": 0, "blocked_domains": 0, "pages": 0, "engine": "", "biblio_cut": biblio_cut}

    prog = st.progress(0.0)
    status = st.empty()
    for i, q in enumerate(queries, 1):
        status.text(f"Ricerca {i}/{len(queries)}…")
        res, engine, blocked = cached_web_search(q, max_sources, use_filters)
        debug["engine"] = engine
        debug["blocked_domains"] += blocked
        debug["web_res"] += len(res)
        res = list(res or [])

        if usa_accademici and i <= max_acc:
            try:
                acc = pae.academic_search(q, max_results=2, mailto=email_polite, include_s2=(usa_s2 and i <= 5))
                debug["academic_res"] += len(acc)
                res.extend(acc)
            except Exception as e:
                debug["engine"] = f"{debug['engine']} | acc_err:{e}"

        if not res:
            records.append({"chunk": q, "url": "", "title": "", "dominio": "", "snippet": "",
                            "fonte_en": "", "fonte_ml": "", "sem_en": 0.0, "sem_ml": 0.0, "strutt": 0.0, "fonte": ""})
        for r in res[:max_sources + 4]:
            fonte = r.get("fonte", "web")
            page = cached_fetch(r["link"], use_filters) if (r["link"] and fonte == "web") else ""
            if page: debug["pages"] += 1
            source_text = (r["snippet"] + " " + page).strip()
            dom = get_domain(r.get("link", ""))
            if r["link"] and r["link"] not in corpus and source_text:
                corpus[r["link"]] = {"url": r["link"], "title": r.get("title", ""), "snippet": r.get("snippet", ""),
                                     "dom": dom, "text": source_text, "fonte": fonte}
            s_str = struct_score(q, source_text)
            cands, _ = split_chunks(source_text, min_len=30, max_len=250, apply_filters=False)
            scores = sem_scores(models, q, [r.get("snippet", "")] + cands[:8])
            records.append({"chunk": q, "url": r.get("link", ""), "title": r.get("title", ""), "dominio": dom,
                            "snippet": r.get("snippet", ""), "fonte_en": scores["en"][1], "fonte_ml": scores["ml"][1],
                            "sem_en": scores["en"][0], "sem_ml": scores["ml"][0], "strutt": s_str * 100, "fonte": fonte})
        prog.progress(i / max(1, len(queries)))
    status.empty()

    corpus_fps = [(c, winnow(tokenize(c["text"]))) for c in corpus.values()]
    all_rows = []
    rec_by_chunk = {}
    for r in records:
        rec_by_chunk.setdefault(r["chunk"], []).append(r)
    for c in chunks:
        fp_c = winnow(tokenize(c))
        best_c, best_s = None, 0.0
        for cobj, fp_corpus in corpus_fps:
            s = struct_score_fp(fp_c, fp_corpus)
            if s > best_s:
                best_s, best_c = s, cobj
        rs = rec_by_chunk.get(c, [])
        max_en = max([r["sem_en"] for r in rs] or [0.0])
        max_ml = max([r["sem_ml"] for r in rs] or [0.0])
        max_str = max([r["strutt"] for r in rs] + [best_s * 100])
        if best_c and best_s * 100 > max([r["strutt"] for r in rs] + [0.0]):
            bp = {"chunk": c, "url": best_c["url"], "title": best_c["title"], "dominio": best_c["dom"],
                  "snippet": best_c["snippet"], "fonte_en": best_c["text"][:300], "fonte_ml": best_c["text"][:300],
                  "sem_en": max_en, "sem_ml": max_ml, "strutt": best_s * 100, "fonte": best_c.get("fonte", "web")}
        elif rs:
            bp = max(rs, key=lambda x: (x["sem_" + primary_key], x["strutt"]))
        else:
            bp = {"chunk": c, "url": "", "title": "", "dominio": "", "snippet": "",
                  "fonte_en": "", "fonte_ml": "", "sem_en": 0.0, "sem_ml": 0.0, "strutt": 0.0, "fonte": ""}
        all_rows.append({"chunk": c, "max_en": max_en, "max_ml": max_ml, "max_str": max_str,
                         "best_p": bp, "best_en": max(rs, key=lambda x: x["sem_en"]) if rs else bp,
                         "best_ml": max(rs, key=lambda x: x["sem_ml"]) if rs else bp,
                         "queried": c in rec_by_chunk})
    st.session_state.update({"rows": all_rows, "quotes": quotes, "doc_name": doc_name,
                             "n_chars": len(work_text), "debug": debug, "n_queries": len(queries),
                             "ai_info": ai_info,
                             "models_loaded": {k: v is not None for k, v in models.items()}})

if "rows" not in st.session_state:
    st.info("Carica un documento e avvia l'analisi.")
    st.stop()

all_rows = st.session_state["rows"]
quotes = st.session_state["quotes"]
debug = st.session_state.get("debug", {})
n_queries = st.session_state.get("n_queries", 0)
ai_info = st.session_state.get("ai_info", {})
doc_name = st.session_state.get("doc_name", "documento")

urls = sorted({r["best_p"]["url"] for r in all_rows if r["best_p"]["url"]})
escluse = st.multiselect("Escludi fonti (es. citazioni corrette)", urls, default=[])
rows = [r for r in all_rows if r["best_p"]["url"] not in escluse]

n_tot = max(1, len(rows))
queried_rows = [r for r in rows if r["queried"]]
n_q = max(1, len(queried_rows))

strutt_sospetti = [r for r in rows if r["max_str"] >= soglia_str]
paraf_strette = [r for r in queried_rows if max(r["max_en"], r["max_ml"]) >= soglia_paraf]
conc_simili = [r for r in queried_rows if soglia_sem <= max(r["max_en"], r["max_ml"]) < soglia_paraf]

pct_str = 100 * len(strutt_sospetti) / n_tot
pct_paraf = 100 * len(paraf_strette) / n_q
pct_conc = 100 * len(conc_simili) / n_q
copertura_web = 100 * len(queried_rows) / n_tot

if len(strutt_sospetti) >= 3 or pct_str >= 5:
    livello, colore = "ALTO — copiatura diretta da verificare", st.error
elif len(paraf_strette) >= 3 or pct_paraf >= 5:
    livello, colore = "MEDIO-ALTO — parafrasi strette da verificare", st.warning
elif len(conc_simili) >= 3 or pct_conc >= 30:
    livello, colore = "BASSO/MEDIO — solo affinità concettuale/di argomento", st.info
else:
    livello, colore = "BASSO", st.success

sospetti = [r for r in rows if (r["max_str"] >= soglia_str) or (r["queried"] and max(r["max_en"], r["max_ml"]) >= soglia_sem)]

tab1, tab2, tab3, tab4 = st.tabs(["📊 Sintesi", "⚖️ Confronto modelli", "🔎 Punti di interesse", "🌐 Fonti"])

with tab1:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Copiatura strutturale", f"{pct_str:.1f}%")
    c2.metric("Parafrasi/lessicale", f"{pct_paraf:.1f}%")
    c3.metric("Affinità concettuale", f"{pct_conc:.1f}%")
    c4.metric("Copertura web/acc.", f"{len(queried_rows)}/{len(rows)} ({copertura_web:.1f}%)")
    c5.metric("Indice IA (euristico)", f"{ai_info.get('score', 0.0):.1f}%")
    colore(livello)
    st.caption(f"Indice IA: {ai_info.get('label', '—')} (euristica preliminare, non prova certa) · Documento: {doc_name} · {st.session_state.get('n_chars',0)} caratteri · Filtri: {'attivi' if use_filters else 'off'}")

    with st.expander("🧠 Dettagli indice IA euristico"):
        st.json(ai_info)

    try:
        pdf_buf = pae.build_pdf_report(rows, quotes, debug, ai_info, doc_name,
                                       {"soglia_str": soglia_str, "soglia_paraf": soglia_paraf, "soglia_sem": soglia_sem})
        pdf_bytes = pdf_buf.getvalue() if hasattr(pdf_buf, "getvalue") else pdf_buf
        st.download_button("📄 Scarica report PDF completo", data=pdf_bytes,
                           file_name=f"PlagioAuctor_{re.sub(r'[^a-zA-Z0-9_-]', '_', doc_name)}.pdf",
                           mime="application/pdf")
    except Exception as e:
        st.error(f"Errore generazione PDF: {e}")

    # Export CSV riepilogo
    csv_rows = []
    for r in rows:
        bp = r["best_p"]
        csv_rows.append({
            "Passaggio": r["chunk"],
            "Sem (max)": round(max(r["max_en"], r["max_ml"]), 3),
            "Strutturale %": round(r["max_str"], 1),
            "Fonte": bp.get("fonte", "web"),
            "URL": bp.get("url", ""),
            "Dominio": bp.get("dominio", ""),
        })
    st.download_button("📊 Scarica CSV", data=pd.DataFrame(csv_rows).to_csv(index=False).encode("utf-8"),
                       file_name="PlagioAuctor_report.csv", mime="text/csv")

    with st.expander("🔧 Diagnostica"):
        st.write({
            "Modello verdetto": primary,
            "Frasi/chunk totali": debug.get("chunks"),
            "Frammenti scartati dai filtri": debug.get("filtered_chunks"),
            "Bibliografia tagliata": debug.get("biblio_cut"),
            "Query eseguite": n_queries,
            "Risultati web": debug.get("web_res"),
            "Risultati accademici": debug.get("academic_res"),
            "Pagine scaricate": debug.get("pages"),
            "Domini bloccati": debug.get("blocked_domains"),
            "Motore/errori": debug.get("engine"),
            "Soglia affinità": soglia_sem,
            "Soglia parafrasi": soglia_paraf,
            "Soglia strutturale %": soglia_str,
            "Copiatura %": round(pct_str, 1),
            "Parafrasi/lessicale %": round(pct_paraf, 1),
            "Affinità concettuale %": round(pct_conc, 1),
        })

with tab2:
    comp = []
    for r in queried_rows:
        comp.append({
            "Passaggio": r["chunk"][:70] + "…",
            "Sem EN": round(r["max_en"], 3),
            "Sem ML": round(r["max_ml"], 3),
            "Strutturale %": round(r["max_str"], 1),
            "Fonte": r["best_p"].get("fonte", "web"),
            "Tipo": "copia" if r["max_str"] >= soglia_str else ("parafrasi" if max(r["max_en"], r["max_ml"]) >= soglia_paraf else ("concetto" if max(r["max_en"], r["max_ml"]) >= soglia_sem else "basso")),
        })
    st.dataframe(pd.DataFrame(comp), use_container_width=True)

with tab3:
    if not sospetti:
        st.success("Nessun passaggio supera le soglie.")
    for i, r in enumerate(sorted(sospetti, key=lambda x: -(x["max_str"] + 100*max(x["max_en"], x["max_ml"]))), 1):
        bp = r["best_p"]
        sem = max(r["max_en"], r["max_ml"])
        with st.expander(f"{i}. Sem {sem:.2f} · Strutt {r['max_str']:.1f}% · [{bp.get('fonte','web')}] {bp['dominio'] or 'nessuna fonte'}"):
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Il tuo testo**"); st.write(r["chunk"])
            with col2:
                st.markdown("**Fonte migliore**"); st.write(bp["fonte_en"] or bp["fonte_ml"] or bp["snippet"] or "—")
                if bp["url"]: st.markdown(f"[{bp['title'] or bp['url']}]({bp['url']})")
            st.caption(f"Queried: {r['queried']} · Sem EN {r['max_en']:.3f} · Sem ML {r['max_ml']:.3f} · Strutt {r['max_str']:.1f}% · Fonte: {bp.get('fonte','web')}")

with tab4:
    fonti = {}
    for r in rows:
        u = r["best_p"]["url"]
        if not u: continue
        if u not in fonti:
            fonti[u] = {"URL": u, "Fonte": r["best_p"].get("fonte", "web"), "Dominio": r["best_p"]["dominio"],
                        "Titolo": r["best_p"]["title"], "Max sem": max(r["max_en"], r["max_ml"]),
                        "Max strutt %": r["max_str"], "Passaggi": 0}
        fonti[u]["Passaggi"] += 1
        fonti[u]["Max sem"] = max(fonti[u]["Max sem"], max(r["max_en"], r["max_ml"]))
        fonti[u]["Max strutt %"] = max(fonti[u]["Max strutt %"], r["max_str"])
    if fonti:
        st.dataframe(pd.DataFrame(list(fonti.values())).sort_values("Max strutt %", ascending=False), use_container_width=True)
    else:
        st.warning("Nessuna fonte web o accademica.")
