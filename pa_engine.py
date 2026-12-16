import io, re, math, time, html, statistics
from collections import Counter
from datetime import datetime
import requests
from bs4 import BeautifulSoup

UA = {"User-Agent": "PlagioAuctor/1.0"}

def select_queries(chunks, target_n, dedup=True):
    if not chunks:
        return []
    if target_n >= len(chunks) or target_n <= 0:
        return chunks[:]
    step = len(chunks) / target_n
    return [chunks[int(i * step)] for i in range(target_n)]

def _openalex_abstract(inv):
    if not inv:
        return ""
    pos = []
    for w, idxs in inv.items():
        for i in idxs:
            pos.append((i, w))
    return " ".join(w for _, w in sorted(pos))

def _crossref_abstract(raw):
    if not raw:
        return ""
    try:
        soup = BeautifulSoup(raw, "html.parser")
        return re.sub(r"\s+", " ", soup.get_text(" ", strip=True))
    except Exception:
        return re.sub(r"<[^>]+>", " ", raw)

def academic_search(query, max_results=2, mailto=None, include_s2=False, timeout=15):
    q = re.sub(r"\s+", " ", (query or "")).strip()[:250]
    if not q:
        return []
    headers = {"User-Agent": f"PlagioAuctor/1.0 (mailto:{mailto})" if mailto else UA["User-Agent"]}
    out = []

    # OpenAlex: /works?search=... senza chiave [reference:0]
    try:
        params = {"search": q, "per_page": max_results}
        if mailto:
            params["mailto"] = mailto
        r = requests.get("https://api.openalex.org/works", params=params, headers=headers, timeout=timeout)
        if r.status_code == 200:
            for it in r.json().get("results", [])[:max_results]:
                doi = it.get("doi") or ""
                url = doi or (it.get("primary_location") or {}).get("landing_page_url") or ""
                abstract = _openalex_abstract(it.get("abstract_inverted_index"))
                title = it.get("display_name") or ""
                snippet = abstract[:1200] if abstract else title
                if url:
                    out.append({"title": title, "link": url, "snippet": snippet, "fonte": "OpenAlex"})
    except Exception:
        pass
    time.sleep(0.2)

    # CrossRef: /works?query.bibliographic=... ; mailto per polite pool [reference:1]
    try:
        params = {"query.bibliographic": q, "rows": max_results}
        if mailto:
            params["mailto"] = mailto
        r = requests.get("https://api.crossref.org/works", params=params, headers=headers, timeout=timeout)
        if r.status_code == 200:
            items = r.json().get("message", {}).get("items", [])
            for it in items[:max_results]:
                title = (it.get("title") or [""])[0]
                doi = it.get("DOI") or ""
                url = f"https://doi.org/{doi}" if doi else (it.get("URL") or "")
                abstract = _crossref_abstract(it.get("abstract"))
                snippet = abstract[:1200] if abstract else (it.get("container-title") or [""])[0]
                if url:
                    out.append({"title": title, "link": url, "snippet": snippet, "fonte": "CrossRef"})
    except Exception:
        pass
    time.sleep(0.2)

    # Semantic Scholar: /graph/v1/paper/search?fields=... [reference:2]
    # Senza API key il rate limit è basso: usarlo solo per poche query [reference:3]
    if include_s2:
        try:
            params = {
                "query": q,
                "limit": max_results,
                "fields": "title,abstract,url,externalIds",
            }
            r = requests.get("https://api.semanticscholar.org/graph/v1/paper/search", params=params, headers=headers, timeout=timeout)
            if r.status_code == 200:
                for it in r.json().get("data", [])[:max_results]:
                    title = it.get("title") or ""
                    doi = (it.get("externalIds") or {}).get("DOI")
                    url = it.get("url") or (f"https://doi.org/{doi}" if doi else "")
                    abstract = (it.get("abstract") or "")[:1200]
                    if url:
                        out.append({"title": title, "link": url, "snippet": abstract or title, "fonte": "SemanticScholar"})
        except Exception:
            pass

    seen, uniq = set(), []
    for r in out:
        key = (r.get("link") or r.get("title") or "").lower()
        if key and key not in seen:
            seen.add(key); uniq.append(r)
    return uniq[: max_results * 3]

def ai_heuristic_score(text):
    text = text or ""
    sents = [s.strip() for s in re.split(r"(?<=[.!?;])\s+|\n+", text) if len(s.strip()) >= 20]
    words = re.findall(r"[0-9a-zàèéìòù']+", text.lower())
    if len(sents) < 5 or len(words) < 50:
        return {"score": 0.0, "label": "Dati insufficienti", "cv": 0.0, "uniformity": 0.0,
                "ttr": 0.0, "entropy": 0.0, "trans_density": 0.0, "rep": 0.0,
                "n_sent": len(sents), "n_words": len(words)}
    lens = []
    for s in sents:
        ws = re.findall(r"[0-9a-zàèéìòù']+", s.lower())
        if ws:
            lens.append(len(ws))
    if len(lens) < 5:
        return {"score": 0.0, "label": "Dati insufficienti", "cv": 0.0, "uniformity": 0.0,
                "ttr": 0.0, "entropy": 0.0, "trans_density": 0.0, "rep": 0.0,
                "n_sent": len(sents), "n_words": len(words)}
    mean_l = statistics.mean(lens)
    stdev_l = statistics.pstdev(lens)
    cv = stdev_l / mean_l if mean_l else 0.0
    uniform = sum(1 for l in lens if abs(l - mean_l) <= 0.25 * mean_l) / len(lens)
    ttr = len(set(words)) / len(words)
    counts = Counter(words)
    total = len(words)
    entropy = -sum((c / total) * math.log2(c / total) for c in counts.values())
    trans = ["inoltre", "tuttavia", "di conseguenza", "in conclusione", "pertanto", "quindi", "infine",
             "in sintesi", "da un lato", "dall'altro", "è importante sottolineare", "va evidenziato",
             "in particolare", "furthermore", "moreover", "in addition", "overall", "ultimately"]
    low = text.lower()
    trans_count = sum(low.count(t) for t in trans)
    trans_density = trans_count / (len(words) / 100.0) if words else 0.0
    trigrams = [" ".join(words[i:i+3]) for i in range(len(words)-2)] if len(words) >= 3 else []
    rep = 1.0 - (len(set(trigrams)) / max(1, len(trigrams))) if trigrams else 0.0
    s_cv = max(0.0, min(1.0, (0.8 - cv) / 0.5))
    s_uniform = max(0.0, min(1.0, (uniform - 0.4) / 0.5))
    s_trans = max(0.0, min(1.0, trans_density / 1.5))
    s_rep = max(0.0, min(1.0, rep / 0.08))
    score = round(100.0 * (0.40 * s_cv + 0.25 * s_uniform + 0.20 * s_trans + 0.15 * s_rep), 1)
    label = "Alto" if score >= 65 else ("Medio" if score >= 40 else "Basso")
    return {"score": score, "label": label, "cv": round(cv, 3), "uniformity": round(uniform * 100, 1),
            "ttr": round(ttr, 3), "entropy": round(entropy, 3), "trans_density": round(trans_density, 2),
            "rep": round(rep * 100, 1), "n_sent": len(sents), "n_words": len(words)}

def _safe_text(s):
    s = s or ""
    return html.escape(s.encode("latin-1", "replace").decode("latin-1"))

def build_pdf_report(rows, quotes, debug, ai_info, doc_name, settings):
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitlePA", parent=styles["Title"], fontName="Helvetica-Bold",
                                 fontSize=18, textColor=colors.HexColor("#1A2B4C"), spaceAfter=12)
    h_style = ParagraphStyle("HPA", parent=styles["Heading2"], fontName="Helvetica-Bold",
                             fontSize=13, textColor=colors.HexColor("#1A2B4C"), spaceBefore=12, spaceAfter=6)
    body = ParagraphStyle("BodyPA", parent=styles["BodyText"], fontName="Helvetica", fontSize=9.5,
                          leading=12, textColor=colors.HexColor("#334155"))
    small = ParagraphStyle("SmallPA", parent=body, fontSize=8, leading=10, textColor=colors.HexColor("#64748B"))

    story = []
    story.append(Paragraph("Plagio Auctor — Report di analisi", title_style))
    story.append(Paragraph(f"Documento: {_safe_text(doc_name)} · Data: {datetime.now().strftime('%d/%m/%Y %H:%M')}", small))
    story.append(Spacer(1, 8))

    n_tot = max(1, len(rows))
    queried = [r for r in rows if r.get("queried")]
    n_q = max(1, len(queried))
    s_str = settings.get("soglia_str", 15)
    s_par = settings.get("soglia_paraf", 0.75)
    s_sem = settings.get("soglia_sem", 0.50)
    pct_str = 100 * len([r for r in rows if r.get("max_str", 0) >= s_str]) / n_tot
    pct_par = 100 * len([r for r in queried if max(r.get("max_en", 0), r.get("max_ml", 0)) >= s_par]) / n_q
    pct_conc = 100 * len([r for r in queried if s_sem <= max(r.get("max_en", 0), r.get("max_ml", 0)) < s_par]) / n_q
    copertura = 100 * len(queried) / n_tot

    story.append(Paragraph("1. Sintesi", h_style))
    data = [
        ["Metrica", "Valore"],
        ["Copiatura strutturale", f"{pct_str:.1f}%"],
        ["Parafrasi strette", f"{pct_par:.1f}%"],
        ["Affinità concettuale", f"{pct_conc:.1f}%"],
        ["Copertura web/accademica", f"{len(queried)}/{len(rows)} ({copertura:.1f}%)"],
        ["Citazioni tra virgolette", str(len(quotes))],
        ["Indice IA euristico", f"{ai_info.get('score', 0):.1f}% ({ai_info.get('label', '—')})"],
    ]
    t = Table(data, colWidths=[180, 300])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1A2B4C")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F8F9FA")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(t)
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        f"Indice IA euristico (preliminare, non prova): CV frasi={ai_info.get('cv','—')}, "
        f"uniformità={ai_info.get('uniformity','—')}%, TTR={ai_info.get('ttr','—')}, "
        f"connettivi/100 parole={ai_info.get('trans_density','—')}, ripetizione trigrammi={ai_info.get('rep','—')}%.",
        small,
    ))
    story.append(PageBreak())

    story.append(Paragraph("2. Punti di interesse", h_style))
    sospetti = [r for r in rows if (r.get("max_str", 0) >= s_str) or (r.get("queried") and max(r.get("max_en", 0), r.get("max_ml", 0)) >= s_sem)]
    if not sospetti:
        story.append(Paragraph("Nessun passaggio supera le soglie impostate.", body))
    else:
        for i, r in enumerate(sorted(sospetti, key=lambda x: -(x.get("max_str", 0) + 100 * max(x.get("max_en", 0), x.get("max_ml", 0))))[:40], 1):
            bp = r.get("best_p", {})
            sem = max(r.get("max_en", 0), r.get("max_ml", 0))
            story.append(Paragraph(
                f"<b>{i}. Sem {sem:.2f} · Strutt {r.get('max_str', 0):.1f}% · {_safe_text(bp.get('dominio') or 'nessuna fonte')}</b>",
                body,
            ))
            story.append(Paragraph(f"<b>Il tuo testo:</b> {_safe_text(r.get('chunk', ''))}", body))
            fonte = bp.get("fonte_en") or bp.get("fonte_ml") or bp.get("snippet") or "—"
            story.append(Paragraph(f"<b>Fonte:</b> {_safe_text(fonte)}", body))
            if bp.get("url"):
                story.append(Paragraph(f"<b>URL:</b> {_safe_text(bp.get('url'))}", small))
            story.append(Spacer(1, 6))
    story.append(PageBreak())

    story.append(Paragraph("3. Fonti", h_style))
    fonti = {}
    for r in rows:
        u = (r.get("best_p") or {}).get("url")
        if not u:
            continue
        if u not in fonti:
            bp = r.get("best_p") or {}
            fonti[u] = {"url": u, "dominio": bp.get("dominio", ""), "titolo": bp.get("title", ""),
                        "max_sem": max(r.get("max_en", 0), r.get("max_ml", 0)),
                        "max_str": r.get("max_str", 0), "passaggi": 0}
        fonti[u]["passaggi"] += 1
    if not fonti:
        story.append(Paragraph("Nessuna fonte web/accademica trovata.", body))
    else:
        fdata = [["URL", "Dominio", "Max sem", "Max strutt %", "Passaggi"]]
        for u, f in sorted(fonti.items(), key=lambda x: -x[1]["max_sem"])[:60]:
            fdata.append([_safe_text(u)[:60], _safe_text(f["dominio"]),
                          f"{f['max_sem']:.2f}", f"{f['max_str']:.1f}", str(f["passaggi"])])
        ft = Table(fdata, colWidths=[180, 80, 55, 65, 45])
        ft.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1A2B4C")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#E2E8F0")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(ft)

    doc.build(story)
    buf.seek(0)
    return buf
