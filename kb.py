# kb.py  -  pip install pymupdf google-genai
# usage:  python kb.py extract | fix | outlook | chunk
import os, re, sys, json, time
from pathlib import Path
import pymupdf
from dotenv import load_dotenv

load_dotenv()

PDF   = "icici-funds.pdf"
AS_OF = "2026-10-31"
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")  # any Flash model your key can use
DELAY = 8                                                   # seconds between Gemini calls
OUT   = Path("kb_out"); OUT.mkdir(exist_ok=True)

doc  = pymupdf.open(PDF)
flat = lambda s: re.sub(r"\s+", " ", s or "").strip()
slug = lambda s: re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
NUM  = re.compile(r"^-?\d[\d,]*\.?\d*$")

def num(x):
    m = re.search(r"-?\d[\d,]*\.?\d*", str(x))
    return float(m.group().replace(",", "")) if m else None

def grab(pat, text, flags=0):
    m = re.search(pat, text, flags)
    return m.group(1).strip() if m else None

def fmt(x, s=""):
    return "n/a" if x in (None, "", []) else f"{x}{s}"

# ------------------------------------------------------------ find fund pages
def find_funds():
    funds, cur = [], None
    for i, pg in enumerate(doc):
        t = pg.get_text()
        if "Scheme Details" in t and "Portfolio as on" in t:
            name = next((l.strip(" *") for l in t.split("\n") if l.startswith("ICICI Prudential")), None)
            cur = {"name": name, "pages": [i]}; funds.append(cur)
        elif "Portfolio as on" in t and cur and i == cur["pages"][-1] + 1:
            cur["pages"].append(i)
        else:
            cur = None
    return funds

# ------------------------------------------------------------ returns table (by position, not text order)
def returns_table(pg):
    W = pg.get_text("words")                      # (x0, y0, x1, y1, text, ...)
    part = [w for w in W if w[4] == "Particulars"]
    if not part: return None
    sch = [w for w in W if w[4] == "Scheme" and w[1] > part[0][1]]
    if not sch: return None
    s = min(sch, key=lambda w: w[1])
    nav = [w for w in W if w[4] == "NAV" and w[1] > s[1]]
    if not nav: return None
    ntop = min(w[1] for w in nav)
    ok = lambda t: bool(NUM.match(t)) or t in ("NA", "-", "–")
    cells = sorted([w for w in W if s[1] - 6 <= w[1] < ntop - 2 and ok(w[4]) and w[0] > s[0] + 60],
                   key=lambda w: w[1])
    rows = []
    for w in cells:
        if rows and abs(w[1] - rows[-1][0][1]) <= 4: rows[-1].append(w)
        else: rows.append([w])
    return [[x[4] for x in sorted(r, key=lambda w: w[0])] for r in rows]

def parse_returns(rows):
    out = {}
    for key, r in zip(("scheme", "benchmark", "additional_benchmark"), rows or []):
        t = r[-8:]                                # last 8 = 1y, 3y, 5y, since inception (cagr, value)
        if len(t) < 8: out[key] = None; continue
        d = {lab: {"cagr": num(t[i]), "value_of_10000": num(t[i + 1])}
             for lab, i in (("1y", 0), ("3y", 2), ("5y", 4), ("since_inception", 6))}
        if len(r) > 8: d["short_term_annualised"] = [num(x) for x in r[:-8]]   # liquid funds etc.
        out[key] = d
    return out

def returns_ok(r):                                # value of Rs 10,000 must match the CAGR
    row = (r.get("returns") or {}).get("scheme")
    if not isinstance(row, dict): return False
    checked = False
    for lab, yrs in (("1y", 1), ("3y", 3), ("5y", 5)):
        cell = row.get(lab)
        if not isinstance(cell, dict): continue   # fund too young for this period
        c, v = num(cell.get("cagr")), num(cell.get("value_of_10000"))
        if c is None or v is None: continue
        checked = True
        if abs(v / (10000 * (1 + c / 100) ** yrs) - 1) > 0.005:
            return False
    return checked

# ------------------------------------------------------------ labelled fields
def category(pg):
    W = pg.get_text("words")
    c = [w for w in W if w[4] == "Category" and w[1] < 120]
    if not c: return None
    c = c[0]
    near = sorted([w for w in W if c[3] - 2 < w[1] < c[3] + 45 and w[0] >= c[0] - 15],
                  key=lambda w: (round(w[1]), w[0]))
    return flat(" ".join(w[4] for w in near)) or None

def description(text):
    m = re.search(r"\(\s*(An?\s.*?)\)\s*\n", text[:2500], re.S)
    return flat(m.group(1)) if m else None

def fields(text):
    ft, d = flat(text), {}
    dt = r"(\d{1,2}-[A-Za-z]+-\d{2,4})"
    d["inception_date"] = grab(r"Inception/Allotment date\s*:\s*" + dt, ft) or grab(r"Date of inception\s*:\s*" + dt, ft)
    d["aum_crore"] = num(grab(r"Closing AUM as on [^:]*:\s*Rs\.?\s*([\d,\.]+)", ft))
    amt = r"\s*:\s*(?:[A-Za-z &/]+:\s*)?Rs\.?\s*([\d,]+)"
    d["min_lumpsum"] = num(grab(r"Application Amount for fresh Subscription" + amt, ft))
    d["min_additional"] = num(grab(r"Min\.?\s*Addl\.?\s*Investment" + amt, ft))
    d["expense_ratio_regular"] = num(grab(r"Base Expense Ratio[^:]*:\s*Other\s*:\s*([\d.]+)%", ft))
    d["expense_ratio_direct"] = num(grab(r"Direct\s*:\s*([\d.]+)%\s*p", ft))
    el = grab(r"Exit [Ll]oad[^:]{0,60}:-?\s*(.*?)\s*(?=Base Expense Ratio|Application Amount|Min\.?\s*Addl|"
              r"Indicative Investment|Inception/Allotment|Fund Managers|NAV \(As on|Monthly AAUM|Closing AUM|For TER)", ft)
    d["exit_load"] = el[:500] if el else None
    rs = grab(r"The risk of the scheme is ([^\n]+)", text, re.I)
    rb = grab(r"The risk of the Benchmark is ([^\n]+)", text, re.I)
    d["risk_scheme"], d["risk_benchmark"] = (rs or "").lower() or None, (rb or "").lower() or None
    d["horizon"] = grab(r"Indicative Investment Horizon\s*:\s*([^\n]+?)(?:\s{2,}|\n|Min\.|Application|$)", text)
    sf = grab(r"suitable for investors who are seeking\*?\s*:\s*(.*?)(?:Top 5|\*Investors should consult|Rating Profile|Scheme Benchmark|$)", ft)
    d["suitable_for"] = [x.strip() for x in re.split(r"\s*[•·]\s*", sf) if x.strip()] if sf else None
    d["std_dev"] = num(grab(r"Std Dev \(Annualised\) :\s*(-?[\d.]+)", ft))
    d["sharpe"] = num(grab(r"Sharpe Ratio :\s*(-?[\d.]+)", ft))
    d["beta"] = num(grab(r"Portfolio Beta :\s*(-?[\d.]+)", ft))
    d["avg_maturity"] = grab(r"Average Maturity\s*:\s*([\d.]+\s*(?:Years?|Days?|Months?))", ft)
    d["modified_duration"] = grab(r"Modified Duration\s*:\s*([\d.]+\s*(?:Years?|Days?|Months?))", ft)
    d["ytm_pct"] = num(grab(r"Annualised Portfolio YTM\*?\s*:\s*([\d.]+)%", ft))
    mg = re.findall(r"((?:Mr\.|Ms\.|Mrs\.)?\s*[A-Z][A-Za-z\.' ]+?)\**\s*\(Managing this fund since ([A-Za-z]+),?\s*(\d{4})\s*&\s*[Oo]verall (\d+) years", ft)
    d["managers"] = [{"name": re.sub(r"^(Mr\.|Ms\.|Mrs\.)\s*", "", n).strip(), "since": f"{m} {y}",
                      "experience_years": int(e)} for n, m, y, e in mg]
    return d

def top5(text, head):                              # layout is: name line, then "9.37%" line
    m = re.search(head + r"[^\n]*\n(.*)", text, re.S)
    if not m: return None
    lines = [l.strip() for l in m.group(1).split("\n") if l.strip()]
    out, i = [], 0
    while i + 1 < len(lines) and len(out) < 5:
        pm = re.fullmatch(r"([\d.]+)%", lines[i + 1])
        if pm and not re.fullmatch(r"[\d.]+%", lines[i]):
            out.append({"name": lines[i], "pct": float(pm.group(1))}); i += 2
        else:
            break
    return out or None

NEEDED = ["category", "inception_date", "risk_scheme", "min_lumpsum", "exit_load", "suitable_for", "managers"]

def issues(r):
    bad = [k for k in NEEDED if not r.get(k)]
    if not returns_ok(r): bad.append("returns")
    return bad

# ------------------------------------------------------------ command 1: extract (no AI)
def cmd_extract():
    recs = []
    for fd in find_funds():
        pg = doc[fd["pages"][0]]; text = pg.get_text()
        all_text = "\n".join(doc[p].get_text() for p in fd["pages"])
        r = {"name": fd["name"], "slug": slug(fd["name"]), "pages": [p + 1 for p in fd["pages"]],
             "category": category(pg), "description": description(text), "as_of": AS_OF}
        r.update(fields(text))
        for k, v in fields(all_text).items():      # risk box / "suitable for" can be on the fund's 2nd page
            if not r.get(k) and v: r[k] = v
        r["returns"] = parse_returns(returns_table(pg))
        r["top5_holdings"] = top5(all_text, "Top 5 Stock Holdings")
        r["top5_sectors"] = top5(all_text, "Top 5 Sector Holdings")
        recs.append(r)
    json.dump(recs, open(OUT / "funds_raw.json", "w"), indent=1, ensure_ascii=False)
    todo = [r for r in recs if issues(r)]
    print(f"{len(recs)} funds extracted, {len(todo)} have gaps (the 'fix' step will ask Gemini about these):")
    for r in todo:
        print(f"  p{r['pages'][0]:<4}{r['name'][:45]:46}{issues(r)}")
    print("\nSpot-check the first few against the PDF:")
    for r in recs[:4]:
        print(" ", r["name"], "|", r["category"], "|", r["risk_scheme"], "|", (r["returns"] or {}).get("scheme"))

# ------------------------------------------------------------ Gemini helper (only used by fix / outlook)
_client = None
def ask_gemini(pages, prompt, tries=5):
    global _client
    from google import genai
    from google.genai import types
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY (or GOOGLE_API_KEY) in .env or the environment.")
    _client = _client or genai.Client(api_key=api_key)
    parts = [types.Part.from_bytes(data=doc[p - 1].get_pixmap(dpi=110).tobytes("png"), mime_type="image/png")
             for p in pages] + [prompt]
    for k in range(tries):
        try:
            resp = _client.models.generate_content(
                model=MODEL, contents=parts,
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0))
            return json.loads(resp.text)
        except Exception as e:
            if any(s in str(e) for s in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE")):
                time.sleep(DELAY * 2 ** k)       # back off, then retry
            else:
                raise
    return None

DESC = {
    "category": "SEBI category printed under 'Category' at the top right",
    "inception_date": "inception / allotment date as printed",
    "risk_scheme": "scheme riskometer level: low, low to moderate, moderate, moderately high, high or very high",
    "exit_load": "exit load, short plain English",
    "min_lumpsum": "minimum application amount for fresh subscription, number in rupees (null if subscriptions are discontinued)",
    "suitable_for": "list of the bullet points after 'suitable for investors who are seeking'",
    "managers": "list of {name, since, experience_years}",
    "returns": 'returns table: {"scheme":{"1y":{"cagr":n,"value_of_10000":n},"3y":{..},"5y":{..},"since_inception":{..}},'
               '"benchmark":{..},"additional_benchmark":{..}}; use null for NA or -',
}

def clean_returns(ret):
    out = {}
    for key in ("scheme", "benchmark", "additional_benchmark"):
        row = ret.get(key) if isinstance(ret, dict) else None
        out[key] = None if not isinstance(row, dict) else {
            lab: ({"cagr": num(row[lab].get("cagr")), "value_of_10000": num(row[lab].get("value_of_10000"))}
                  if isinstance(row.get(lab), dict) else None)
            for lab in ("1y", "3y", "5y", "since_inception")}
    return out

def merge(r, got, need=()):
    if isinstance(got, list):                      # Gemini sometimes returns a bare list
        if len(need) == 1 and not any(isinstance(x, dict) and need[0] in x for x in got):
            got = {need[0]: got}
        else:
            got = {k: v for x in got if isinstance(x, dict) for k, v in x.items()}
    if not isinstance(got, dict):
        return
    for k, v in got.items():
        if k == "returns":
            if isinstance(v, dict) and not returns_ok(r):
                r["returns"] = clean_returns(v)
        elif not r.get(k) and v not in (None, [], ""):
            r[k] = v

# ------------------------------------------------------------ command 2: fix gaps with Gemini (resumable)
def cmd_fix():
    recs = json.load(open(OUT / "funds_raw.json"))
    (OUT / "fixes").mkdir(exist_ok=True)
    for r in recs:
        need = [k for k in issues(r) if k in DESC]
        cache = OUT / "fixes" / f"{r['slug']}.json"
        if need and not cache.exists():
            prompt = (f"This is a page of an Indian mutual fund factsheet for {r['name']}. Return ONE JSON object with ONLY these keys:\n"
                      + "\n".join(f"- {k}: {DESC[k]}" for k in need)
                      + "\nCopy numbers exactly as printed. Never calculate or guess. Use null if not shown.")
            got = ask_gemini([r["pages"][0]], prompt)
            cache.write_text(json.dumps(got or {}, ensure_ascii=False))
            print("asked Gemini:", r["name"], need); time.sleep(DELAY)
        if cache.exists(): merge(r, json.load(open(cache, encoding="utf-8")), need)
    json.dump(recs, open(OUT / "funds.json", "w"), indent=1, ensure_ascii=False)
    left = [(r["name"], issues(r)) for r in recs if issues(r)]
    print("saved kb_out/funds.json | still incomplete:", len(left))
    for n, i in left: print("  ", n, i)

# ------------------------------------------------------------ command 3: market outlook pages 5-13 (chart pages -> prose)
OUTLOOK_PROMPT = ('This is a page from a mutual fund house\'s monthly factsheet (economic overview / market outlook). '
                  'Return JSON {"topic": short title, "summary": 250-350 words of plain prose covering what every chart '
                  'and paragraph says, with all key numbers, units and dates exactly as printed. No opinions of your own.}')

def cmd_outlook():
    d = OUT / "outlook"; d.mkdir(exist_ok=True)
    for p in range(5, 14):
        f = d / f"p{p}.json"
        if f.exists(): continue
        f.write_text(json.dumps(ask_gemini([p], OUTLOOK_PROMPT) or {}, ensure_ascii=False))
        print("page", p, "done"); time.sleep(DELAY)

# ------------------------------------------------------------ command 4: build chunks (no AI)
def fund_chunks(r):
    ret = r.get("returns") or {}
    def line(key):
        d = ret.get(key) or {}
        return ", ".join(f"{lab.replace('_', ' ')} {fmt((d.get(lab) or {}).get('cagr'), '%')}"
                         for lab in ("1y", "3y", "5y", "since_inception"))
    hold = ", ".join(f"{h['name']} {h['pct']}%" for h in r.get("top5_holdings") or [])
    sect = ", ".join(f"{h['name']} {h['pct']}%" for h in r.get("top5_sectors") or [])
    risk = ", ".join(f"{k.replace('_', ' ')} {r[k]}" for k in
                     ("std_dev", "sharpe", "beta", "avg_maturity", "modified_duration", "ytm_pct") if r.get(k) is not None)
    mgr = "; ".join(f"{m['name']} (since {m['since']}, {m['experience_years']} years experience)" for m in r.get("managers") or [])
    parts = {
        "profile": f"{r['name']} is a {fmt(r.get('category'))} fund. {r.get('description') or ''} "
                   f"Launched {fmt(r.get('inception_date'))}. Riskometer: scheme {fmt(r.get('risk_scheme'))}, "
                   f"benchmark {fmt(r.get('risk_benchmark'))}. Suitable for investors seeking: "
                   f"{'; '.join(r.get('suitable_for') or []) or 'n/a'}. Indicative horizon: {fmt(r.get('horizon'))}.",
        "performance": f"Growth option CAGR as of {AS_OF}. Scheme: {line('scheme')}. Benchmark: {line('benchmark')}. "
                       f"Additional benchmark: {line('additional_benchmark')}. Past performance may or may not be sustained in future.",
        "costs_and_terms": f"Minimum first investment Rs {fmt(r.get('min_lumpsum'))}, additional Rs {fmt(r.get('min_additional'))}. "
                           f"Exit load: {fmt(r.get('exit_load'))}. Base expense ratio: regular {fmt(r.get('expense_ratio_regular'), '%')}, "
                           f"direct {fmt(r.get('expense_ratio_direct'), '%')}. Fund size: Rs {fmt(r.get('aum_crore'))} crore.",
        "portfolio_and_risk": f"Top holdings: {hold or 'n/a'}. Top sectors: {sect or 'n/a'}. Risk indicators: {risk or 'n/a'}.",
        "managers": f"Fund managers: {mgr or 'n/a'}.",
    }
    head = f"[{r['name']} | {fmt(r.get('category'))} | data as of {AS_OF}]"
    return [{"id": f"{r['slug']}::{k}", "text": f"{head}\n{v}",
             "metadata": {"doc_type": "fund", "kind": k, "fund": r["name"], "category": r.get("category"),
                          "risk": r.get("risk_scheme"), "pages": r["pages"], "as_of": AS_OF}}
            for k, v in parts.items()]

def pack(paras, size=300):
    out, buf, n = [], [], 0
    for p in paras:
        buf.append(p); n += len(p.split())
        if n >= size: out.append("\n".join(buf)); buf, n = [], 0
    if buf: out.append("\n".join(buf))
    return out

def cmd_chunk():
    src = OUT / "funds.json"
    recs = json.load(open(src if src.exists() else OUT / "funds_raw.json"))
    chunks = [c for r in recs for c in fund_chunks(r)]
    for f in sorted((OUT / "outlook").glob("p*.json")) if (OUT / "outlook").exists() else []:
        o = json.load(open(f))
        if o.get("summary"):
            chunks.append({"id": f"outlook-{f.stem}", "text": f"[Market view | ICICI Prudential factsheet | data as of {AS_OF}]\n{o.get('topic', '')}: {o['summary']}",
                           "metadata": {"doc_type": "market_view", "pages": [int(f.stem[1:])], "as_of": AS_OF}})
    for p in (181, 182, 183):                       # glossary / how-to-read pages
        paras = [b[4].strip() for b in doc[p - 1].get_text("blocks") if len(b[4].strip()) > 40]
        for i, t in enumerate(pack(paras)):
            chunks.append({"id": f"glossary-p{p}-{i}", "text": f"[Glossary | ICICI Prudential factsheet]\n{t}",
                           "metadata": {"doc_type": "glossary", "pages": [p]}})
    with open(OUT / "chunks.jsonl", "w") as fh:
        for c in chunks: fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"{len(recs)} funds -> {len(chunks)} chunks in kb_out/chunks.jsonl")

if __name__ == "__main__":
    cmds = {"extract": cmd_extract, "fix": cmd_fix, "outlook": cmd_outlook, "chunk": cmd_chunk}
    cmds.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__ or "python kb.py extract|fix|outlook|chunk"))()