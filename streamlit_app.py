#!/usr/bin/env python3
"""Sektor-ETF Viewer fuer Streamlit.  Start lokal: streamlit run streamlit_app.py
Kurse: Yahoo Finance (Fallback Twelve Data, Key in st.secrets['TWELVEDATA_KEY']). Positionen: SSGA-Holdings-Datei.
Ohne Internet/zum Testen: Haken 'Demodaten' in der Seitenleiste."""
import hashlib, hmac, io, json, os, random, re, time, zipfile
import datetime as dt
import urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

NAMES = {'XLB': 'Materials', 'XLC': 'Communication', 'XLE': 'Energy', 'XLF': 'Financials', 'XLI': 'Industrials',
         'XLK': 'Technology', 'XLP': 'Staples', 'XLRE': 'Real Estate', 'XLU': 'Utilities', 'XLV': 'Health Care',
         'XLY': 'Discretionary', '^GSPC': 'S&P 500', '^IXIC': 'Nasdaq Comp.'}
UP, DN = '#26a69a', '#ef5350'
SSGA = {'XLB', 'XLC', 'XLE', 'XLF', 'XLI', 'XLK', 'XLP', 'XLRE', 'XLU', 'XLV', 'XLY', '^GSPC'}
UA = {'User-Agent': 'Mozilla/5.0'}

# ---------------------------------------------------------------- Daten
def _yahoo(sym, days):
    p1 = 0 if days is None else int(time.time()) - days * 86400
    url = 'https://query1.finance.yahoo.com/v8/finance/chart/%s?period1=%d&period2=%d&interval=1d&events=history' % (
        urllib.parse.quote(sym), max(p1, 0), int(time.time()) + 86400)
    r = json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=20))['chart']['result'][0]
    off, q, rows = r['meta'].get('gmtoffset', 0), r['indicators']['quote'][0], []
    for i, t in enumerate(r.get('timestamp') or []):
        if q['close'][i] is None or q['open'][i] is None:
            continue
        d = dt.datetime.fromtimestamp(t + off, dt.timezone.utc).date()
        rows.append((d, q['open'][i], q['high'][i], q['low'][i], q['close'][i], q['volume'][i] or 0))
    return rows, r['meta'].get('shortName')


def _twelve(sym, days):
    try:
        key = st.secrets['TWELVEDATA_KEY']
    except Exception:
        raise RuntimeError('Yahoo nicht erreichbar und kein TWELVEDATA_KEY gesetzt')
    u = 'https://api.twelvedata.com/time_series?symbol=%s&interval=1day&outputsize=%d&apikey=%s' % (
        urllib.parse.quote({'^GSPC': 'SPX', '^IXIC': 'IXIC'}.get(sym, sym)), 5000 if days is None else min(5000, days), key)
    j = json.load(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=30))
    return [(dt.date.fromisoformat(v['datetime'][:10]), float(v['open']), float(v['high']), float(v['low']),
             float(v['close']), float(v.get('volume') or 0)) for v in reversed(j['values'])]


def _demo(sym, days):
    rnd = random.Random(sym)
    p, d, rows = 100 + rnd.random() * 50, dt.date.today() - dt.timedelta(days=days or 7500), []
    while d <= dt.date.today():
        if d.weekday() < 5:
            o = p
            p *= 1 + rnd.gauss(0.0003, 0.012)
            rows.append((d, o, max(o, p) * 1.005, min(o, p) * .995, p, rnd.randint(1, 9) * 1e6))
        d += dt.timedelta(1)
    return rows


def bars_raw(sym, days, demo):
    """days=None -> volle Historie. Liefert DataFrame (Index Datum; o,h,l,c,v) oder leeres DataFrame."""
    try:
        rows = _demo(sym, days) if demo else _yahoo(sym, days)[0]
    except Exception:
        try:
            rows = [] if demo else _twelve(sym, days)
        except Exception:
            rows = []
    df = pd.DataFrame(rows, columns=['d', 'o', 'h', 'l', 'c', 'v'])
    if df.empty:
        return df
    df['d'] = pd.to_datetime(df['d'])
    return df.drop_duplicates('d').set_index('d').sort_index()


@st.cache_data(ttl=3600, show_spinner=False)
def get_bars(sym, days, demo):
    return bars_raw(sym, days, demo)


def qrow(df):
    """Kennzahlen wie in der Original-App (Tag, 1W, 1M, YTD, 1J, 52W, RSI, SMA-Abstand)."""
    if df is None or len(df) < 2:
        return {}
    c, L, day = df['c'], df['c'].iloc[-1], df.index[-1]

    def at(t):
        i = df.index.searchsorted(pd.Timestamp(t), side='right') - 1
        return c.iloc[i] if i >= 0 else None

    def pc(x):
        return (L / x - 1) * 100 if x else None

    def sma(n):
        return c.iloc[-n:].mean() if len(c) >= n else None

    cc = c.iloc[-301:].tolist()
    g = [max(cc[i] - cc[i - 1], 0) for i in range(1, len(cc))]
    lo_ = [max(cc[i - 1] - cc[i], 0) for i in range(1, len(cc))]
    rsi = None
    if len(g) >= 14:
        ag, al = sum(g[:14]) / 14, sum(lo_[:14]) / 14
        for i in range(14, len(g)):
            ag, al = (ag * 13 + g[i]) / 14, (al * 13 + lo_[i]) / 14
        rsi = 100 if al == 0 else 100 - 100 / (1 + ag / al)
    hi, lo = df['h'].iloc[-252:].max(), df['l'].iloc[-252:].min()
    return dict(last=L, chg=L - c.iloc[-2], chg_pct=pc(c.iloc[-2]), w1=pc(at(day - dt.timedelta(7))),
                m1=pc(at(day - dt.timedelta(30))), ytd=pc(at(dt.datetime(day.year - 1, 12, 31))),
                y1=pc(at(day - dt.timedelta(365))), from_hi=pc(hi), from_lo=pc(lo), vol=df['v'].iloc[-1], rsi=rsi,
                sma50=pc(sma(50)), sma200=pc(sma(200)))


# ---------------------------------------------------------------- Positionen (SSGA)
def xlsx_rows(data):
    z = zipfile.ZipFile(io.BytesIO(data))
    ns = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
    ss = [''.join(t.text or '' for t in si.iter(ns + 't')) for si in ET.fromstring(z.read('xl/sharedStrings.xml')).iter(ns + 'si')] if 'xl/sharedStrings.xml' in z.namelist() else []
    sheets = []
    for sheet in sorted(n for n in z.namelist() if re.fullmatch(r'xl/worksheets/sheet\d+\.xml', n)):
        rows = []
        for row in ET.fromstring(z.read(sheet)).iter(ns + 'row'):
            cells = {}
            for k, c in enumerate(row.iter(ns + 'c')):
                m = re.match(r'[A-Z]+', c.get('r') or '')
                col = m.group() if m else 'C%d' % k
                v, t = c.find(ns + 'v'), c.get('t')
                if t == 'inlineStr':
                    cells[col] = ''.join(x.text or '' for x in c.iter(ns + 't'))
                elif v is not None and v.text is not None:
                    cells[col] = ss[int(v.text)] if t == 's' else v.text
            rows.append(cells)
        sheets.append(rows)
    return sheets


def parse_holdings(rows):
    hdr, out, asof = None, [], None
    for r_ in rows:
        v = {k: str(x).strip() for k, x in r_.items()}
        for x in v.values():
            m = re.search(r'as of\s+(.+)', x, re.I)
            if m and asof is None:
                asof = m.group(1)
        if hdr is None:
            low = {k: x.lower() for k, x in v.items()}
            f = lambda names: next((k for k, x in low.items() if x in names), None)
            nc, ic = f(('name', 'security name', 'holding')), f(('identifier', 'ticker', 'symbol', 'security identifier'))
            wc = next((k for k, x in low.items() if x.startswith('weight')), None)
            if nc and ic and wc:
                hdr = (nc, ic, wc)
            continue
        try:
            t = v[hdr[1]].upper()
            w = float(v[hdr[2]].replace('%', '').replace(',', ''))
            n = v.get(hdr[0]) or t
        except (KeyError, ValueError):
            continue
        if re.fullmatch(r'[A-Z][A-Z0-9.\-]{0,5}', t) and w > 0 and t != 'USD' and 'CASH' not in n.upper():
            out.append((t.replace('.', '-'), n, w))
    return out, asof


def holdings_from_bytes(data):
    for sh in xlsx_rows(data):
        rows, asof = parse_holdings(sh)
        if rows:
            return rows, asof
    raise RuntimeError('Datei geladen, aber Spalten nicht erkannt')


@st.cache_data(ttl=20 * 3600, show_spinner=False)
def get_holdings(etf, demo):
    """-> (Liste (Ticker, Name, Gewicht), Stand). Wirft bei Fehlern."""
    if demo:
        return [('DM%02d' % i, 'Demo Company %d' % i, 10.0 - i * .2) for i in range(40)], 'demo'
    if etf not in SSGA:
        raise RuntimeError('Positionsdaten gibt es nur für die SPDR-Sektor-ETFs und den S&P 500. Für %s ist nur der Chart verfügbar.' % etf)
    url = 'https://www.ssga.com/library-content/products/fund-data/etfs/us/holdings-daily-us-en-%s.xlsx' % {'^GSPC': 'spy'}.get(etf, etf.lower())
    req = urllib.request.Request(url, headers={
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8', 'Accept-Language': 'en-US,en;q=0.9',
        'Referer': 'https://www.ssga.com/us/en/individual/etfs'})
    return holdings_from_bytes(urllib.request.urlopen(req, timeout=30).read())


@st.cache_data(ttl=3600, show_spinner=False)
def holdings_table(rows, n, demo):
    """Kennzahlen fuer die n groessten Positionen (parallel geladen, ca. 420 Tage)."""
    rows = list(rows)[:n]
    with ThreadPoolExecutor(8) as ex:
        dfs = list(ex.map(lambda r: bars_raw(r[0], 420, demo), rows))
    return [{'Ticker': t, 'Name': nm, 'w': w, **qrow(df)} for (t, nm, w), df in zip(rows, dfs)]


@st.cache_data(ttl=3600, show_spinner=False)
def sector_rows(items, demo):
    with ThreadPoolExecutor(6) as ex:
        dfs = list(ex.map(lambda it: bars_raw(it[0], 420, demo), items))
    return [{'Ticker': s, 'Name': n, **qrow(d)} for (s, n), d in zip(items, dfs)]


# ---------------------------------------------------------------- Tabelle
COLS = {'Gewicht': 'w', 'Tag %': 'chg_pct', 'Kurs': 'last', 'Tag abs': 'chg', '1W %': 'w1', '1M %': 'm1', 'YTD %': 'ytd',
        '1J %': 'y1', 'vs 52W-Hoch': 'from_hi', 'vs 52W-Tief': 'from_lo', 'Volumen': 'vol', 'RSI 14': 'rsi',
        'vs SMA50': 'sma50', 'vs SMA200': 'sma200'}
PCT = {'chg_pct', 'w1', 'm1', 'ytd', 'y1', 'from_hi', 'from_lo', 'sma50', 'sma200'}


def fvol(v):
    return '–' if v is None or pd.isna(v) else ('%.2fB' % (v / 1e9) if v >= 1e9 else '%.1fM' % (v / 1e6) if v >= 1e6 else '%dK' % round(v / 1e3))


def make_table(rows, cols):
    """DataFrame (sortierbar per Klick auf den Spaltenkopf) + Styler mit Formaten/Farben."""
    keep = ['Ticker', 'Name'] + [c for c in cols]
    df = pd.DataFrame([{**{'Ticker': r['Ticker'], 'Name': r['Name']}, **{c: r.get(COLS[c]) for c in cols}} for r in rows], columns=keep)
    df = df.astype({c: 'float64' for c in cols})
    fm = {c: (lambda v: '–' if pd.isna(v) else '%+.2f%%' % v) for c in cols if COLS[c] in PCT}
    fm.update({c: (lambda v: '–' if pd.isna(v) else '%.2f%%' % v) for c in cols if COLS[c] == 'w'})
    fm.update({c: (lambda v: '–' if pd.isna(v) else '%.2f' % v) for c in cols if COLS[c] in ('last', 'chg', 'rsi')})
    fm.update({c: fvol for c in cols if COLS[c] == 'vol'})
    sty = df.style.format(fm)
    pc = [c for c in cols if COLS[c] in PCT]
    if pc:
        sty = sty.map(lambda v: '' if pd.isna(v) else 'color:%s' % (UP if v >= 0 else DN), subset=pc)
    return df, sty


RISE = {'chg_pct', 'chg', 'w1', 'm1', 'ytd', 'y1'}  # Spalten, in denen "steigend" Sinn ergibt


def summary_table(df, cols):
    """Eine Zeile 'steigend/gesamt' je Zeitraum (gesamt = Positionen mit Kurs in dieser Spalte). Gleiche Spalten wie die Tabelle."""
    row = {'Ticker': '↑ / ges.', 'Name': 'steigend / gesamt'}
    for c in cols:
        if COLS[c] in RISE:
            v = df[c].dropna()
            row[c] = '%d/%d' % ((v > 0).sum(), len(v))
        else:
            row[c] = ''
    sdf = pd.DataFrame([row], columns=['Ticker', 'Name'] + list(cols))

    def color(v):
        try:
            up, tot = (int(x) for x in v.split('/'))
        except ValueError:
            return ''
        return 'color:%s;font-weight:bold' % (UP if tot and up * 2 > tot else DN if tot and up * 2 < tot else '#d1d4dc')
    return sdf.style.map(color, subset=[c for c in cols if COLS[c] in RISE])


def table_cfg(cols):
    """Feste Spaltenbreiten, damit Summenzeile und Tabelle untereinander ausgerichtet sind."""
    cfg = {'Ticker': st.column_config.Column(width='small'), 'Name': st.column_config.Column(width='medium')}
    cfg.update({c: st.column_config.Column(width='small') for c in cols})
    return cfg


# ---------------------------------------------------------------- Chart + Zeichnungen
TOOLS = {'tl': 'Trendlinie', 'ray': 'Strahl', 'h': 'Horizontale', 'hray': 'Horizontaler Strahl', 'vr': 'Vertikale',
         'fib': 'Fibonacci', 'fibx': 'Fib-Extension', 'rect': 'Rechteck', 'txt': 'Text'}
NEED = {'tl': 2, 'ray': 2, 'h': 1, 'hray': 1, 'vr': 1, 'fib': 2, 'fibx': 3, 'rect': 2, 'txt': 1}
FIB, FX = [0, .236, .382, .5, .618, .786, 1], [0, .382, .618, 1, 1.618, 2.618]
FIBC = ['#787b86', '#f44336', '#ff9800', '#4caf50', '#009688', '#2196f3', '#787b86']
FXC = ['#787b86', '#ff9800', '#4caf50', '#2196f3', '#f44336', '#9c27b0']
VIEW = {'D': 250, 'W': 260, 'M': 120}
KEEP = {'D': 1500, 'W': 1040, 'M': 400}  # so viele Balken werden an den Browser geschickt
PAD = {'D': 14, 'W': 70, 'M': 300}  # Leerraum rechts in Tagen


def agg(df, tf):
    if tf == 'D' or df.empty:
        return df
    g = df.resample('W-MON' if tf == 'W' else 'MS', **(dict(label='left', closed='left') if tf == 'W' else {}))
    out = pd.DataFrame({'o': g['o'].first(), 'h': g['h'].max(), 'l': g['l'].min(), 'c': g['c'].last(), 'v': g['v'].sum()})
    return out.dropna(subset=['o'])


def ma_series(c, kind, n):
    s = c.ewm(span=n, adjust=False).mean() if kind == 'EMA' else c.rolling(n).mean()
    s.iloc[:max(n - 1, 0)] = float('nan')
    return s


def ray_end(p0, p1, x_left, x_right):
    """Verlaengert p0->p1 bis zum rechten (bzw. linken) Rand. Punkte: (Zeit, Preis)."""
    (t0, y0), (t1, y1) = p0, p1
    if t1 == t0:
        return t1, y1
    tx = x_right if t1 > t0 else x_left
    return tx, y0 + (y1 - y0) * ((tx - t0) / (t1 - t0))


def add_drawing(fig, d, x_left, x_right):
    k, pts = d['k'], [(pd.Timestamp(p['t']), float(p['p'])) for p in d['pts']]
    line = lambda x0, y0, x1, y1, col, dash=None, w=1.5: fig.add_shape(
        type='line', x0=x0, y0=y0, x1=x1, y1=y1, xref='x', yref='y', line=dict(color=col, width=w, dash=dash or 'solid'), layer='above', row=1, col=1)
    label = lambda x, y, text, col: fig.add_annotation(x=x, y=y, text=text, showarrow=False, xanchor='left', yanchor='bottom',
                                                        font=dict(color=col, size=10), row=1, col=1)
    blue = '#2962ff'
    if k == 'tl':
        line(pts[0][0], pts[0][1], pts[1][0], pts[1][1], blue)
    elif k == 'ray':
        tx, ty = ray_end(pts[0], pts[1], x_left, x_right)
        line(pts[0][0], pts[0][1], tx, ty, blue)
    elif k == 'h':
        line(x_left, pts[0][1], x_right, pts[0][1], blue)
    elif k == 'hray':
        line(pts[0][0], pts[0][1], x_right, pts[0][1], blue)
    elif k == 'vr':
        fig.add_vline(x=pts[0][0], line=dict(color=blue, width=1.5))
    elif k == 'rect':
        fig.add_shape(type='rect', x0=pts[0][0], y0=pts[0][1], x1=pts[1][0], y1=pts[1][1], xref='x', yref='y',
                      line=dict(color=blue, width=1.5), fillcolor='rgba(41,98,255,0.13)', layer='above', row=1, col=1)
    elif k == 'fib':
        (t0, p0), (t1, p1) = pts
        xa, xb = min(t0, t1), max(t0, t1)
        for f, col in zip(FIB, FIBC):
            pr = p1 + (p0 - p1) * f
            line(xa, pr, xb, pr, col)
            label(xa, pr, '%s (%.2f)' % (f, pr), col)
    elif k == 'fibx':
        (t0, p0), (t1, p1), (t2, p2) = pts
        fig.add_trace(go.Scatter(x=[t0, t1, t2], y=[p0, p1, p2], mode='lines', line=dict(color='#787b86', width=1, dash='dash'),
                                 hoverinfo='skip', showlegend=False), row=1, col=1)
        xa = min(t0, t1, t2)
        for f, col in zip(FX, FXC):
            pr = p2 + (p1 - p0) * f
            line(xa, pr, x_right, pr, col)
            label(xa, pr, '%s (%.2f)' % (f, pr), col)
    elif k == 'txt':
        fig.add_annotation(x=pts[0][0], y=pts[0][1], text=d.get('tx', ''), showarrow=False, font=dict(color='#ffeb3b', size=13), row=1, col=1)


def make_fig(df, title, tf, kind, mas, drawings):
    b = agg(df, tf)
    mser = [ma_series(b['c'], m['t'], m['n']) for m in mas]
    b, mser = b.iloc[-KEEP[tf]:], [x.iloc[-KEEP[tf]:] for x in mser]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.8, .2], vertical_spacing=.02)
    if kind == 'candle':
        fig.add_trace(go.Candlestick(x=b.index, open=b['o'], high=b['h'], low=b['l'], close=b['c'], name=title,
                                     increasing_line_color=UP, decreasing_line_color=DN, increasing_fillcolor=UP, decreasing_fillcolor=DN), row=1, col=1)
    else:
        fig.add_trace(go.Scatter(x=b.index, y=b['c'], mode='lines', line=dict(color='#2962ff', width=2), name=title), row=1, col=1)
    fig.add_trace(go.Bar(x=b.index, y=b['v'], marker_color=[UP if c >= o else DN for o, c in zip(b['o'], b['c'])], opacity=.4,
                         name='Volumen', showlegend=False), row=2, col=1)
    for m, ser in zip(mas, mser):
        fig.add_trace(go.Scatter(x=b.index, y=ser, mode='lines', line=dict(color=m['c'], width=1),
                                 name='%s %d' % (m['t'], m['n'])), row=1, col=1)
    last = b.index[-1]
    view = b.iloc[-VIEW[tf]:]
    x_left, x_right = view.index[0], last + pd.Timedelta(days=PAD[tf])
    lo, hi = view['l'].min(), view['h'].max()
    pad = (hi - lo) * .05 or 1
    for d in drawings:
        try:
            add_drawing(fig, d, x_left, x_right)
        except Exception:
            pass
    fig.update_layout(template='plotly_dark', paper_bgcolor='#131722', plot_bgcolor='#131722', height=720, margin=dict(l=10, r=10, t=30, b=10),
                      xaxis_rangeslider_visible=False, hovermode='x unified', dragmode='pan',
                      legend=dict(orientation='h', y=1.04), uirevision='%s-%s-%s' % (title, tf, kind))
    fig.update_xaxes(range=[x_left, x_right], gridcolor='#1e222d', **({'rangebreaks': [dict(bounds=['sat', 'mon'])]} if tf == 'D' else {}))
    fig.update_yaxes(gridcolor='#1e222d', side='right')
    fig.update_yaxes(range=[lo - pad, hi + pad], row=1, col=1)
    return fig


def default_points(tool, df):
    """Sinnvolle Startwerte: Tief/Hoch der letzten 120 Handelstage, letzter Kurs."""
    w = df.iloc[-120:]
    tl_, th_ = w['l'].idxmin(), w['h'].idxmax()
    lo, hi, last_d, last_c = w['l'].min(), w['h'].max(), df.index[-1], df['c'].iloc[-1]
    if tool in ('fib', 'tl', 'ray', 'rect'):
        return [(tl_.date(), float(lo)), (th_.date(), float(hi))]
    if tool == 'fibx':
        return [(tl_.date(), float(lo)), (th_.date(), float(hi)), (last_d.date(), float(last_c))]
    return [(last_d.date(), float(last_c))]


# ---------------------------------------------------------------- Login + Speicher
DEFAULT_COLS = ['Tag %', '1W %', '1M %', 'YTD %']
MA_COLORS = ['#ff9800', '#2962ff', '#e91e63', '#9c27b0', '#00bcd4', '#8bc34a']
DEFAULT_MA = [{'t': 'SMA', 'n': 50, 'c': '#ff9800'}, {'t': 'SMA', 'n': 200, 'c': '#2962ff'}]
LOCAL_DIR = os.environ.get('SEKTOR_DATA', 'userdata')  # nur Notbehelf: auf der Community Cloud nicht dauerhaft


def hash_pw(pw, iters=200000):
    salt = os.urandom(16)
    return 'pbkdf2$%d$%s$%s' % (iters, salt.hex(), hashlib.pbkdf2_hmac('sha256', pw.encode(), salt, iters).hex())


def check_pw(pw, stored):
    try:
        _, it, salt, h = stored.split('$')
        return hmac.compare_digest(hashlib.pbkdf2_hmac('sha256', pw.encode(), bytes.fromhex(salt), int(it)).hex(), h)
    except Exception:
        return False


def get_users():
    """Benutzer aus den Secrets ([users] name = "pbkdf2$..."). None = kein Login konfiguriert."""
    try:
        u = {str(k).strip().lower(): str(v) for k, v in dict(st.secrets['users']).items()}
        return u or None
    except Exception:
        return None


@st.cache_resource
def fail_log():
    return {}


def login_gate():
    """-> (Benutzername, Login aktiv). Zeigt das Anmeldeformular und stoppt, solange niemand angemeldet ist."""
    users, ss = get_users(), st.session_state
    if users is None:
        return 'local', False
    if ss.get('user') in users:
        return ss['user'], True
    st.title('Sektor-ETF Viewer')
    with st.form('login'):
        name = st.text_input('Name')
        pw = st.text_input('Passwort', type='password')
        ok = st.form_submit_button('Anmelden')
    if ok:
        name, now, log = name.strip().lower(), time.time(), fail_log()
        log[name] = [t for t in log.get(name, []) if t > now - 600]
        if len(log[name]) >= 10:
            st.error('Zu viele Fehlversuche für diesen Namen – bitte 10 Minuten warten.')
        elif name in users and check_pw(pw, users[name]):
            log.pop(name, None)
            ss['user'] = name
            st.rerun()
        else:
            check_pw(pw, 'pbkdf2$200000$00$00')  # gleiche Rechenzeit, egal ob der Name existiert
            log[name].append(now)
            time.sleep(1)
            st.error('Name oder Passwort falsch')
    st.stop()


def _sb():
    try:
        sb = st.secrets['supabase']
        return str(sb['url']).rstrip('/'), str(sb['key'])
    except Exception:
        return None


def _local_path(user):
    return os.path.join(LOCAL_DIR, re.sub(r'[^a-z0-9_.-]', '_', user) + '.json')


def store_load(user):
    """Einstellungen + Zeichnungen eines Benutzers. Supabase (dauerhaft) oder lokale Datei (fluechtig). Wirft bei Fehlern."""
    sb = _sb()
    if sb:
        req = urllib.request.Request('%s/rest/v1/sektor_kv?username=eq.%s&select=data' % (sb[0], urllib.parse.quote(user, safe='')),
                                     headers={'apikey': sb[1], 'Authorization': 'Bearer ' + sb[1]})
        r = json.load(urllib.request.urlopen(req, timeout=15))
        return r[0]['data'] if r else {}
    try:
        return json.load(open(_local_path(user), encoding='utf-8'))
    except FileNotFoundError:
        return {}


def store_save(user, data):
    sb = _sb()
    if sb:
        req = urllib.request.Request('%s/rest/v1/sektor_kv' % sb[0], method='POST', data=json.dumps([{'username': user, 'data': data}]).encode(),
                                     headers={'apikey': sb[1], 'Authorization': 'Bearer ' + sb[1], 'Content-Type': 'application/json',
                                              'Prefer': 'resolution=merge-duplicates,return=minimal'})
        urllib.request.urlopen(req, timeout=15).read()
        return
    os.makedirs(LOCAL_DIR, exist_ok=True)
    json.dump(data, open(_local_path(user), 'w', encoding='utf-8'))


def visible_names():
    """Standard-ETFs (ohne die entfernten) plus selbst hinzugefuegte Symbole."""
    ss = st.session_state
    hid = set(ss.get('hidden', []))
    return {**{k: v for k, v in NAMES.items() if k not in hid}, **ss['extra']}


def load_user(user):
    ss = st.session_state
    if ss.get('loaded') == user:
        return
    for k in ('ma', 'extra', 'draw', 'pref', 'hidden'):
        ss.pop(k, None)
    try:
        data, ss['store_ok'], ss['store_err'] = store_load(user), True, None
    except Exception as e:  # nicht ueberschreiben, wenn Laden fehlgeschlagen ist
        data, ss['store_ok'], ss['store_err'] = {}, False, 'Einstellungen konnten nicht geladen werden: %s' % e
    ss['ma'] = data.get('ma') or [dict(m) for m in DEFAULT_MA]
    ss['extra'], ss['draw'], ss['pref'] = data.get('extra') or {}, data.get('draw') or {}, data.get('pref') or {}
    ss['hidden'] = [h for h in (data.get('hidden') or []) if h in NAMES]
    ss['saved'] = json.dumps({'ma': ss['ma'], 'extra': ss['extra'], 'draw': ss['draw'], 'pref': ss['pref'], 'hidden': ss['hidden']}, sort_keys=True)
    pf, nm = ss['pref'], visible_names()
    ss['etf'] = pf['etf'] if pf.get('etf') in nm else ('XLK' if 'XLK' in nm else next(iter(nm)))
    ss['tf'] = pf['tf'] if pf.get('tf') in ('D', 'W', 'M') else 'D'
    ss['kind'] = pf['kind'] if pf.get('kind') in ('candle', 'line') else 'candle'
    ss['nmax'] = min(120, max(10, int(round(int(pf.get('nmax', 50)) / 10) * 10)))
    old = pf.get('cols', DEFAULT_COLS)
    old = DEFAULT_COLS if set(old) == {'1W %', 'YTD %', 'Tag %'} else old
    ss['cols'] = [c for c in COLS if c in old]
    ss['demo'], ss['mt'], ss['mn'], ss['new_ticker'], ss['add_err'] = False, 'SMA', 20, '', None
    ss['loaded'] = user


def persist(user):
    ss = st.session_state
    if ss.get('loaded') != user or not ss.get('store_ok'):
        return
    data = {'ma': ss['ma'], 'extra': ss['extra'], 'draw': ss['draw'], 'pref': ss.get('pref', {}), 'hidden': ss.get('hidden', [])}
    blob = json.dumps(data, sort_keys=True)
    if blob == ss.get('saved'):
        return
    try:
        store_save(user, data)
        ss['saved'], ss['store_err'] = blob, None
    except Exception as e:
        ss['store_err'] = 'Speichern fehlgeschlagen: %s' % e


# ---------------------------------------------------------------- Callbacks (laufen VOR dem Neuaufbau der Seite -> ein Klick genuegt)
def cb_add_ma():
    ss = st.session_state
    ss['ma'].append({'t': ss['mt'], 'n': int(ss['mn']), 'c': MA_COLORS[len(ss['ma']) % len(MA_COLORS)]})


def cb_rm_ma(i):
    if 0 <= i < len(st.session_state['ma']):
        st.session_state['ma'].pop(i)


def cb_clear():
    st.cache_data.clear()


def cb_logout():
    ss = st.session_state
    for k in list(ss.keys()):
        del ss[k]


def cb_add_ticker():
    ss = st.session_state
    new, ss['add_err'] = (ss.get('new_ticker') or '').strip().upper(), None
    if not re.fullmatch(r'[\^A-Z0-9.=\-]{1,12}', new):
        ss['add_err'] = 'Bitte einen gültigen Ticker eingeben (z. B. QQQ).'
        return
    if new in NAMES or new in ss['extra']:
        if new in ss['hidden']:
            ss['hidden'].remove(new)
        ss['etf'], ss['new_ticker'] = new, ''
        return
    try:
        if ss.get('demo'):
            nm = new
        else:
            rows, nm = _yahoo(new, 30)
            if not rows:
                raise RuntimeError('keine Kursdaten')
        ss['extra'][new], ss['etf'], ss['new_ticker'] = nm or new, new, ''
    except Exception as e:
        ss['add_err'] = 'Ticker „%s“ nicht gefunden (%s).' % (new, e)


def cb_rm_etf():
    ss = st.session_state
    cur = ss.get('etf')
    if len(visible_names()) <= 1:
        return
    if cur in ss['extra']:
        ss['extra'].pop(cur)
    elif cur in NAMES and cur not in ss['hidden']:
        ss['hidden'].append(cur)
    rest = visible_names()
    ss['etf'] = 'XLK' if 'XLK' in rest else next(iter(rest))


def cb_restore():
    st.session_state['hidden'] = []


def cb_add_draw(sym):
    ss = st.session_state
    tool = ss['tool_' + sym]
    pts = [{'t': pd.Timestamp(ss['%s_%s_d%d' % (sym, tool, i)]).isoformat(), 'p': float(ss['%s_%s_p%d' % (sym, tool, i)])} for i in range(NEED[tool])]
    d = {'k': tool, 'pts': pts}
    if tool == 'txt':
        d['tx'] = ss.get('%s_tx' % sym, '')
    ss['draw'].setdefault(sym, []).append(d)


def cb_del_draw(sym, i):
    lst = st.session_state['draw'].get(sym, [])
    if 0 <= i < len(lst):
        lst.pop(i)


def cb_import_draw():
    ss = st.session_state
    up = ss.get('dup')
    if up is None:
        return
    try:
        data = json.loads(up.getvalue())
        if not isinstance(data, dict):
            raise ValueError
        ss['draw'] = data
        ss['dup_msg'] = 'Zeichnungen geladen.'
    except Exception:
        ss['dup_msg'] = 'Datei ungültig.'


# ---------------------------------------------------------------- App
def app(user, auth):
    ss = st.session_state
    load_user(user)

    names = visible_names()
    with st.sidebar:
        st.header('Sektor-ETF Viewer')
        if auth:
            c1, c2 = st.columns([2, 1])
            c1.caption('Angemeldet: **%s**' % user)
            c2.button('Abmelden', on_click=cb_logout)
        if ss.get('store_err'):
            st.error(ss['store_err'])
        elif not _sb():
            st.caption('Hinweis: Ohne Supabase-Speicher gehen Einstellungen und Zeichnungen beim Neustart der App verloren.')
        demo = st.checkbox('Demodaten (ohne Internet)', key='demo')
        opts = list(names)
        etf = st.selectbox('Symbol', opts, key='etf', format_func=lambda s: '%s – %s' % (s, names.get(s, s)))
        with st.form('addform', clear_on_submit=False):
            st.text_input('Ticker hinzufügen', key='new_ticker', placeholder='z. B. QQQ oder AAPL')
            st.form_submit_button('＋ Hinzufügen', on_click=cb_add_ticker)
        if ss.get('add_err'):
            st.error(ss['add_err'])
        st.button('🗑 %s entfernen' % etf, on_click=cb_rm_etf, disabled=len(names) <= 1)
        if ss['hidden']:
            st.button('Entfernte Standard-ETFs wiederherstellen (%d)' % len(ss['hidden']), on_click=cb_restore)
        tf = st.radio('Zeitraum', ['D', 'W', 'M'], key='tf', horizontal=True, format_func={'D': 'Tag', 'W': 'Woche', 'M': 'Monat'}.get)
        kind = st.radio('Darstellung', ['candle', 'line'], key='kind', horizontal=True, format_func={'candle': 'Kerzen', 'line': 'Linie'}.get)
        st.subheader('Gleitende Durchschnitte')
        a, b_ = st.columns(2)
        a.selectbox('Typ', ['SMA', 'EMA'], key='mt')
        b_.number_input('Länge', 2, 400, key='mn')
        st.button('+ MA', on_click=cb_add_ma)
        for i, m in enumerate(ss['ma']):
            st.button('✕ %s %d' % (m['t'], m['n']), key='rm%d_%s_%d' % (i, m['t'], m['n']), on_click=cb_rm_ma, args=(i,))
        st.subheader('Tabelle')
        nmax = st.slider('Anzahl Positionen', 10, 120, step=10, key='nmax')
        st.multiselect('Spalten', list(COLS), key='cols')
        cols = [c for c in COLS if c in ss['cols']]  # feste Reihenfolge: Tag, Woche, Monat, YTD ...
        st.button('Daten aktualisieren', on_click=cb_clear)
    ss['pref'] = {'etf': etf, 'tf': tf, 'kind': kind, 'nmax': nmax, 'cols': cols}

    left, right = st.columns([3, 2])

    # ---- rechte Seite: Tabellen
    sym = etf
    with right:
        t1, t2 = st.tabs(['Positionen', 'Sektoren'])
        with t1:
            try:
                hrows, asof = get_holdings(etf, demo)
            except Exception as e:
                hrows, asof = [], None
                if etf in SSGA:
                    st.warning('Positionen nicht verfügbar: %s' % e)
                    up = st.file_uploader('SSGA-Holdings-Datei (.xlsx) manuell hochladen', type='xlsx', key='hup_' + etf)
                    if up:
                        try:
                            hrows, asof = holdings_from_bytes(up.getvalue())
                        except Exception as e2:
                            st.error(str(e2))
                else:
                    st.info(str(e))
            if hrows:
                st.caption('Positionen, Stand %s – Zeile anklicken für den Chart, Spaltenkopf anklicken zum Sortieren' % asof)
                with st.spinner('Kurse der Positionen werden geladen …'):
                    rows = holdings_table(tuple(hrows), nmax, demo)
                if cols and rows:
                    sdf, _ = make_table(rows, cols)
                    sort_col = '1W %' if '1W %' in cols else cols[0]
                    order = sdf[sort_col].sort_values(ascending=False, na_position='last').index
                    sdf, sty = make_table([rows[i] for i in order], cols)
                    st.dataframe(summary_table(sdf, cols), hide_index=True, column_config=table_cfg(cols))
                    ev = st.dataframe(sty, hide_index=True, height=620, on_select='rerun', column_config=table_cfg(cols),
                                      selection_mode='single-row', key='tbl_' + etf)
                    if ev.selection.rows:
                        sym = sdf.iloc[ev.selection.rows[0]]['Ticker']
        with t2:
            if cols:
                srows = sector_rows(tuple(names.items()), demo)
                scols = [c for c in cols if c != 'Gewicht'] or ['Tag %']
                sdf2, sty = make_table(srows, scols)
                st.dataframe(summary_table(sdf2, scols), hide_index=True, column_config=table_cfg(scols))
                st.dataframe(sty, hide_index=True, column_config=table_cfg(scols))

    # ---- linke Seite: Chart
    with left:
        df = get_bars(sym, None, demo)
        if df.empty:
            st.error('Keine Kursdaten für %s (Yahoo nicht erreichbar?). Tipp: „Demodaten“ aktivieren oder TWELVEDATA_KEY setzen.' % sym)
            return
        drawings = ss['draw'].setdefault(sym, [])
        st.subheader('%s  %s' % (sym, names.get(sym, '')))
        fig = make_fig(df, sym, tf, kind, ss['ma'], drawings)
        st.plotly_chart(fig, config={
            'scrollZoom': True, 'displaylogo': False,
            'modeBarButtonsToAdd': ['drawline', 'drawopenpath', 'drawrect', 'eraseshape']})
        st.caption('Schnellzeichnen über die Symbolleiste im Chart (nur temporär). Dauerhafte Zeichnungen: Formular unten.')

        with st.expander('Zeichnung hinzufügen', expanded=False):
            tool = st.selectbox('Werkzeug', list(TOOLS), format_func=TOOLS.get, key='tool_' + sym)
            dflt = default_points(tool, df)
            for i in range(NEED[tool]):
                c1, c2 = st.columns(2)
                c1.date_input('Punkt %d – Datum' % (i + 1), value=dflt[i][0], key='%s_%s_d%d' % (sym, tool, i))
                c2.number_input('Punkt %d – Preis' % (i + 1), value=float(dflt[i][1]), format='%.2f', key='%s_%s_p%d' % (sym, tool, i))
            if tool == 'txt':
                st.text_input('Text', key='%s_tx' % sym)
            st.button('Hinzufügen', key='add_' + sym, on_click=cb_add_draw, args=(sym,))
        if drawings:
            with st.expander('Zeichnungen (%d)' % len(drawings), expanded=True):
                for i, d in enumerate(drawings):
                    st.button('✕ %s %d' % (TOOLS[d['k']], i + 1), key='del_%s_%d_%d' % (sym, i, len(drawings)), on_click=cb_del_draw, args=(sym, i))
        with st.expander('Zeichnungen sichern / laden'):
            st.download_button('Sichern (JSON)', json.dumps(ss['draw']), 'zeichnungen.json', 'application/json')
            st.file_uploader('Laden', type='json', key='dup', on_change=cb_import_draw)
            if ss.get('dup_msg'):
                st.caption(ss['dup_msg'])


def main():
    st.set_page_config(page_title='Sektor-ETF Viewer', layout='wide')
    user, auth = login_gate()
    try:
        app(user, auth)
    finally:
        persist(user)


if __name__ == '__main__':
    main()
