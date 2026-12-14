#!/usr/bin/env python3
"""
J Law M.E.T.A. weekly scanner — Python port of the TradingView indicator "JLaw META v2.3".

Data comes from the official TradingView MCP connector. Large connector results are saved by
Claude Code as JSON files under ~/.claude/projects/*/tool-results/, and this script reads them
directly (no hand-copying of numbers):

  * one  mcp-tv-run-screener  result  -> the universe (latest file is used)
  * many mcp-tv-get-ohlcv     results -> daily bars per symbol (symbol is inside each file)
    - AMEX:SPY (benchmark), INDEX:S5FI / INDEX:S5TH (breadth, optional), and each candidate

Usage
  python3 jlaw_scanner.py candidates            # stage 1: pick symbols that need daily bars
  python3 jlaw_scanner.py scan                  # stage 2: full J Law logic -> report + JSON
Options: --since-hours 12  (only use tool-result files newer than this), --out DIR

Educational tool only, not financial advice.
"""
import argparse, glob, json, math, os, sys, time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

# ───────────────────────── Settings (mirror the Pine inputs) ─────────────────────────
CFG = dict(
    capital=10000.0, tier="Standard", maxStopPct=0.05, minRR=3.0, maxAcctRisk=0.005,
    aggrWin=False, aggrRisk=0.01, minRRRes=4.0, trigger="buystop",
    distLook=20, distAlert=4, distRed=6, abnDrop=0.03, mktOverride="Auto", idxMeta=False,
    minPrice=12.0, minDollarVol=30e6, minMcap=2e9, nearHighPct=0.25, minAboveLow=0.30,
    req1020=True, reqVolNormal=True, maxExtPct=0.15,
    rsMult=2.0, rsFloor=0.03, use6M=False, rsFloor6=0.05,
    maTol=0.015, lvlTol=0.02, minEdges=3, pivLen=5,
    useVcp=True, vcpSeg=20, tightLen=10, maxFirst=0.35, maxLast=0.10,
    earnWarnDays=21, ignoreProj=True, vRunPct=0.12, vBars=12, blockV=False,
    s2BaseLen=60, s2CrossBars=40,
    momPct=0.08, momVolMult=2.0, momLook=20, strongMom=0.20, rsDownLook=20, rsDownNeed=0.60,
    prefDolVol=100e6, reqMom=False,
    useNasdaq=True,   # also read the market through QQQ; the weaker of SPY / QQQ decides (needs NASDAQ:QQQ bars)
)
ALLOC = {"Standard": 0.20, "Strong": 0.30, "Ace": 0.50}
TIER_EDGES = {"Standard": 3, "Strong": 4, "Ace": 5}
MIN_BARS = 260

# ───────────────────────── Loading connector results ─────────────────────────
def result_files(kind, since_hours):
    pats = [os.path.expanduser(f"~/.claude/projects/**/tool-results/mcp-TradingView-mcp-tv-{kind}-*.txt"),
            f"/tmp/claude-tool-results/**/mcp-TradingView-mcp-tv-{kind}-*.txt"]   # newer sessions save here
    files = [f for p in pats for f in glob.glob(p, recursive=True)]
    if since_hours:
        cutoff = time.time() - since_hours * 3600
        files = [f for f in files if os.path.getmtime(f) >= cutoff]
    return sorted(files, key=os.path.getmtime)

def load_json(f):
    with open(f) as fh:
        return json.load(fh)

def load_screener(since_hours):
    files = result_files("run-screener", since_hours)
    if not files:
        sys.exit("No screener result file found. Run the universe screen first (limit 500).")
    d = load_json(files[-1])
    return pd.DataFrame(d["data"]["rows"]), files[-1]

def bars_to_df(d):
    b = d["bars"]
    if isinstance(b, dict):
        df = pd.DataFrame({k: b[k] for k in ["t", "o", "h", "l", "c", "v"]})
    else:
        df = pd.DataFrame(b)[["t", "o", "h", "l", "c", "v"]]
    df["date"] = pd.to_datetime(df["t"], unit="s", utc=True).dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
    df = df.drop_duplicates("date").set_index("date").sort_index()
    return df.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})[["open", "high", "low", "close", "volume"]]

def load_bars(since_hours, extra_dir=None):
    out = {}
    files = result_files("get-ohlcv", since_hours)
    if extra_dir:
        files += sorted(glob.glob(os.path.join(extra_dir, "*.json")), key=os.path.getmtime)
    for f in files:   # later files win
        try:
            d = load_json(f)
            if d.get("interval", "1D") not in ("1D", "D"):
                continue
            out[d["symbol"]] = bars_to_df(d)
        except Exception as e:
            print(f"  ! could not read {f}: {e}", file=sys.stderr)
    return out

# ───────────────────────── Indicator helpers (Pine-compatible) ─────────────────────────
def sma(s, n): return s.rolling(n).mean()
def ema(s, n): return s.ewm(span=n, adjust=False).mean()
def rma(s, n):
    a = s.copy() * np.nan
    vals = s.values; res = np.full(len(vals), np.nan)
    if len(vals) >= n:
        res[n - 1] = np.nanmean(vals[:n])
        for i in range(n, len(vals)):
            res[i] = (res[i - 1] * (n - 1) + vals[i]) / n
    return pd.Series(res, index=s.index)
def atr(df, n):
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return rma(tr, n)
def bars_since(cond):
    """Pine ta.barssince on the last bar (None if never)."""
    idx = np.flatnonzero(cond.fillna(False).values)
    return None if len(idx) == 0 else int(len(cond) - 1 - idx[-1])

def pivots(df, n):
    """Confirmed pivots like Pine ta.pivothigh/pivotlow(n, n): list of (pivot_bar, value, confirm_bar)."""
    H, L = df["high"].values, df["low"].values
    ph, pl = [], []
    for i in range(n, len(H) - n):
        if H[i] > H[i - n:i].max() and H[i] >= H[i + 1:i + n + 1].max():
            ph.append((i, float(H[i]), i + n))
        if L[i] < L[i - n:i].min() and L[i] <= L[i + 1:i + n + 1].min():
            pl.append((i, float(L[i]), i + n))
    return ph, pl

# ───────────────────────── Market state (J Law signals) ─────────────────────────
def is_quad(d):
    return d.weekday() == 4 and d.month in (3, 6, 9, 12) and 15 <= d.day <= 21

def market_state(spy, br50=None, br200=None, name="SPY"):
    c = spy["close"]; v = spy["volume"]
    chg = c / c.shift(1) - 1
    avgv = sma(v, 50)
    quad = pd.Series([is_quad(d) for d in spy.index], index=spy.index)
    dist = (chg <= 0.002) & (v > v.shift(1)) & (v > avgv) & ~quad
    distCnt = int(dist.iloc[-CFG["distLook"]:].sum())
    abn = (chg <= -CFG["abnDrop"]) | ((spy["open"] < c.shift(1) * 0.99) & (c < spy["open"]) & (chg < -0.01))
    abnBars = bars_since(abn)
    lowest126 = chg.rolling(126).min()
    run3m = c.shift(1) / c.shift(64) - 1
    climax = (chg <= lowest126) & (run3m > 0.15)
    climaxBars = bars_since(climax)
    wk = c.resample("W-FRI").last().dropna()
    # Pine: weekly sma(close,10)[1] with lookahead -> previous completed week
    last_date = spy.index[-1]
    wk_done = wk[wk.index <= last_date] if last_date.weekday() == 4 else wk[wk.index < last_date]
    w10s, w40s = sma(wk_done, 10), sma(wk_done, 40)
    w10, w40, w40ago = w10s.iloc[-2], w40s.iloc[-2], w40s.iloc[-6]
    spyC = c.iloc[-1]
    s20, s50, s200 = sma(c, 20).iloc[-1], sma(c, 50).iloc[-1], sma(c, 200).iloc[-1]
    hi63 = c.rolling(63).max().iloc[-1]
    b50 = b50ago = b200 = None
    if br50 is not None and len(br50) > 21:
        b50, b50ago = br50["close"].iloc[-1], br50["close"].iloc[-21]
    if br200 is not None and len(br200) > 1:
        b200 = br200["close"].iloc[-1]
    uptrendW = (w10 > w40) and (w40 >= w40ago)
    abnRecent = abnBars is not None and abnBars < 5
    climaxRec = climaxBars is not None and climaxBars < 10
    nearHi = spyC >= hi63 * 0.97
    breadthDiv = b50 is not None and nearHi and (b50 < b50ago - 10 or b50 < 50)
    autoRed = (not uptrendW) or spyC < s200 or distCnt >= CFG["distRed"] or climaxRec or (distCnt >= CFG["distAlert"] and abnRecent and breadthDiv)
    autoGreen = (not autoRed) and spyC > s50 and distCnt < CFG["distAlert"] and not abnRecent and not breadthDiv
    state = 0 if autoRed else 2 if autoGreen else 1
    ov = CFG["mktOverride"]
    if ov in ("Green", "Yellow", "Red"):
        state = {"Green": 2, "Yellow": 1, "Red": 0}[ov]
    reasons = []
    if not uptrendW: reasons.append(f"{name} 10-wk MA not above a flat/rising 40-wk MA")
    if spyC < s200: reasons.append(f"{name} below its 200-day MA")
    if distCnt >= CFG["distRed"]: reasons.append(f"{distCnt} distribution days in {CFG['distLook']} sessions")
    elif distCnt >= CFG["distAlert"]: reasons.append(f"{distCnt} distribution days (alert)")
    if climaxRec: reasons.append("climax-exit day in the last 10 sessions")
    if abnRecent: reasons.append("abnormal down day in the last 5 sessions")
    if breadthDiv: reasons.append("breadth divergence")
    if state == 1 and spyC <= s50: reasons.append(f"{name} below its 50-day MA")
    bottom = int(uptrendW) + int(b50 is not None and b50 >= 70) + int(b200 is not None and b200 >= 60)
    return dict(state=state, label={2: "GREEN", 1: "YELLOW", 0: "RED"}[state], reasons=reasons,
                spy=round(float(spyC), 2), spy50=round(float(s50), 2), spy200=round(float(s200), 2),
                w10=round(float(w10), 2), w40=round(float(w40), 2), distCnt=distCnt,
                abnBars=abnBars, climaxBars=climaxBars, breadth50=None if b50 is None else round(float(b50), 1),
                breadth200=None if b200 is None else round(float(b200), 1), bottomScore=bottom,
                spyRet21=float(c.iloc[-1] / c.iloc[-22] - 1), spyRet126=float(c.iloc[-1] / c.iloc[-127] - 1),
                date=str(spy.index[-1].date()))

# ───────────────────────── Stage 1: candidates from the screener ─────────────────────────
def stage1(scr, spyRet21=None):
    s = scr.copy()
    num = lambda k: pd.to_numeric(s.get(k), errors="coerce")
    c = num("close")
    ok = (c >= CFG["minPrice"]) & (num("market_cap_basic") >= CFG["minMcap"])
    ok &= num("AvgValue.Traded_30d").fillna(0) >= CFG["minDollarVol"] * 0.8
    ok &= (c > num("SMA150")) & (c > num("SMA200")) & (num("SMA150") > num("SMA200"))
    ok &= (num("SMA50") > num("SMA150")) & (c > num("SMA50"))
    ok &= c >= num("price_52_week_low") * (1 + CFG["minAboveLow"])
    ok &= c >= num("price_52_week_high") * (1 - CFG["nearHighPct"])
    if CFG["req1020"]:
        ok &= num("SMA10") >= num("SMA20") * 0.995          # small tolerance; exact check in stage 2
    ok &= c <= num("SMA20") * (1 + CFG["maxExtPct"])
    if spyRet21 is not None:
        need = max(CFG["rsMult"] * spyRet21, CFG["rsFloor"]) * 100
        ok &= num("Perf.1M") >= need * 0.9                  # small tolerance; exact check in stage 2
    out = s[ok.fillna(False)].copy()
    # rank by how close each stock is to a possible entry: low near the 10/20/50 MA (pullback)
    # or close near its 3-month high (VCP pivot / breakout); strongest 3-month RS breaks ties
    lo = pd.to_numeric(out["low"], errors="coerce")
    dist = pd.concat([(lo / pd.to_numeric(out[m], errors="coerce") - 1).abs() for m in ("SMA10", "SMA20", "EMA20", "SMA50")]
                     + [(pd.to_numeric(out["close"], errors="coerce") / pd.to_numeric(out["High.3M"], errors="coerce") - 1).abs()], axis=1).min(axis=1)
    out["_prox"] = dist
    return out.sort_values(["_prox", "Perf.3M"], ascending=[True, False])

# ───────────────────────── Stage 2: full J Law logic for one symbol ─────────────────────────
def analyse(sym, df, spy, mkt, row):
    C = CFG
    if len(df) < MIN_BARS:
        return dict(symbol=sym, error=f"only {len(df)} bars")
    df = df.copy()
    spyc = spy["close"].reindex(df.index).ffill()
    o, h, l, c, v = df["open"], df["high"], df["low"], df["close"], df["volume"]
    s10, s20, e20, s50, s150, s200 = sma(c, 10), sma(c, 20), ema(c, 20), sma(c, 50), sma(c, 150), sma(c, 200)
    av50 = sma(v, 50); a10, a50 = atr(df, 10), atr(df, 50)
    i = len(df) - 1
    last = lambda s, k=0: float(s.iloc[i - k])
    close, high, low = last(c), last(h), last(l)

    dollarVol = last(sma(c * v, 50))
    hi52, lo52 = last(h.rolling(252).max()), last(l.rolling(252).min())
    mcap = float(row.get("market_cap_basic") or np.nan) if row is not None else np.nan
    liquidOK = close >= C["minPrice"] and dollarVol >= C["minDollarVol"] and (np.isnan(mcap) or mcap >= C["minMcap"])
    t = dict(
        t1=close > last(s150) and close > last(s200), t2=last(s150) > last(s200), t3=last(s200) > last(s200, 21),
        t4=last(s50) > last(s150) and last(s50) > last(s200), t5=close > last(s50),
        t6=close >= lo52 * (1 + C["minAboveLow"]), t7=close >= hi52 * (1 - C["nearHighPct"]))
    templateOK = all(t.values())
    mom1020 = last(s10) >= last(s20)
    ret21, ret126 = close / last(c, 21) - 1, close / last(c, 126) - 1
    need1M = max(C["rsMult"] * mkt["spyRet21"], C["rsFloor"])
    need6M = max(C["rsMult"] * mkt["spyRet126"], C["rsFloor6"])
    rsOK = ret21 >= need1M and (not C["use6M"] or ret126 >= need6M)
    rsLine = c / spyc
    rsNearHigh = last(rsLine) >= last(rsLine.rolling(63).max()) * 0.95
    looseOK = (not C["reqVolNormal"]) or last(a10) <= last(a50) * 1.2
    notExt = close <= last(s20) * (1 + C["maxExtPct"])

    # earnings (calendar days, from the TradingView screener row)
    daysToEarn = None
    ed = row.get("earnings_release_next_date") if row is not None else None
    if isinstance(ed, str) and ed:
        daysToEarn = (pd.Timestamp(ed) - df.index[-1]).days
    earnLimit = 21 if C["tier"] == "Ace" else 7
    earnOK = daysToEarn is None or daysToEarn > earnLimit
    earnWarn = daysToEarn is not None and 0 <= daysToEarn <= C["earnWarnDays"]

    lowV = last(l.rolling(C["vBars"]).min())
    vShape = close / lowV - 1 >= C["vRunPct"]
    cross = (s50 > s200) & (s50.shift(1) <= s200.shift(1))
    crossBars = bars_since(cross)
    s150Turn = last(s150) > last(s150, 5) and last(s150, 20) <= last(s150, 40) * 1.01
    baseBreak = close > last(h.rolling(C["s2BaseLen"]).max().shift(1)) and last(v) > last(av50)
    stage2Start = liquidOK and close > last(s200) and last(s50) > last(s200) and baseBreak and \
        ((crossBars is not None and crossBars <= C["s2CrossBars"]) or s150Turn) and ret21 >= mkt["spyRet21"]

    # momentum layer
    dayChg = c / c.shift(1) - 1
    gapUp = o > h.shift(1)
    volSpike = v >= av50 * C["momVolMult"]
    bigDay = volSpike & ((dayChg >= C["momPct"]) | (gapUp & (dayChg >= C["momPct"] * 0.5)))
    upVolDay = (c > c.shift(1)) & (v > av50)
    multiDay = (upVolDay.astype(int).rolling(3).sum() == 3) & (c / c.shift(3) - 1 >= C["momPct"])
    momBars = bars_since(bigDay | multiDay)
    strongBars = bars_since(volSpike & (dayChg >= C["strongMom"]))
    momRecent = momBars is not None and momBars <= C["momLook"]
    momStrong = strongBars is not None and strongBars <= C["momLook"]
    hiLen = min(C["momLook"] + 1, max(1, (momBars or 0) + 1))
    hiSince = float(h.iloc[i - hiLen + 1:i + 1].max())
    vol3 = last(sma(v, 3))
    momPull = momRecent and (momBars or 0) >= 2 and close <= hiSince * 0.97 and vol3 < last(av50)
    spyChg = spyc / spyc.shift(1) - 1
    spyDown = spyChg <= -0.003
    beat = spyDown & (dayChg > spyChg)
    downCnt = int(spyDown.iloc[-C["rsDownLook"]:].sum()); beatCnt = int(beat.iloc[-C["rsDownLook"]:].sum())
    rsDownPct = beatCnt / downCnt if downCnt else None
    rsDownOK = downCnt >= 2 and (rsDownPct or 0) >= C["rsDownNeed"]
    dolVolPref = dollarVol >= C["prefDolVol"]

    gapBig = ((o / c.shift(1) - 1).abs() >= 0.20) | (dayChg.abs() >= 0.20)
    gapBars = bars_since(gapBig)
    rng10 = (last(h.rolling(10).max()) - last(l.rolling(10).min())) / close
    pinned = gapBars is not None and 5 <= gapBars <= 60 and rng10 <= 0.03 and last(sma(v, 10)) < last(av50) * 0.6
    selectOK = (not pinned) and liquidOK and templateOK and rsOK and ((not C["req1020"]) or mom1020) and looseOK and notExt

    # swing points as of the last bar
    n = C["pivLen"]
    ph, pl = pivots(df, n)
    ph = [p for p in ph if p[2] <= i]; pl = [p for p in pl if p[2] <= i]
    ph1 = ph[-2] if len(ph) >= 2 else None; ph2 = ph[-1] if ph else None
    pl1 = pl[-2] if len(pl) >= 2 else None; pl2 = pl[-1] if pl else None
    # BOL: last swing high that price closed above (crossing bar)
    bol = None
    cur_ph = None; phs = {p[2]: p for p in ph}
    for k in range(len(df)):
        if k in phs: cur_ph = phs[k][1]
        if cur_ph is not None and k > 0 and c.iloc[k] > cur_ph and c.iloc[k - 1] <= cur_ph:
            bol = cur_ph
    def line(p1, p2):  # value at bar i of the line through two pivots
        (b1, y1, _), (b2, y2, _) = p1, p2
        return y2 + (y2 - y1) / (b2 - b1) * (i - b2) if b2 != b1 else None
    haveH = ph1 is not None and ph2 is not None and ph2[0] > ph1[0]
    haveL = pl1 is not None and pl2 is not None and pl2[0] > pl1[0]
    utl = line(pl1, pl2) if haveL and pl2[1] > pl1[1] else None
    trl = line(ph1, ph2) if haveH and ph2[1] > ph1[1] else None
    dtl = line(ph1, ph2) if haveH and ph2[1] < ph1[1] else None
    slopeH = (ph2[1] - ph1[1]) / (ph2[0] - ph1[0]) if haveH else None
    slopeL = (pl2[1] - pl1[1]) / (pl2[0] - pl1[0]) if haveL else None
    chanBot = pl2[1] + slopeH * (i - pl2[0]) if (trl is not None and pl2) else None
    chanTop = ph2[1] + slopeL * (i - ph2[0]) if (utl is not None and ph2) else None

    nearMA = lambda m: m is not None and not math.isnan(m) and m * (1 - C["maTol"]) <= low <= m * (1 + C["maTol"])
    nearLvl = lambda x: x is not None and x > 0 and x * (1 - C["lvlTol"]) <= low <= x * (1 + C["lvlTol"])
    lo3 = float(l.iloc[i - 2:i + 1].min())
    shake = lambda x: x is not None and lo3 < x * 0.995 and close > x
    quad = pd.Series([is_quad(d) for d in df.index], index=df.index)
    lowVolDown = (c < c.shift(1)) & ((v < av50) | quad)
    lowVolCount = int(lowVolDown.iloc[-3:].sum())
    wk = c.resample("W-FRI").last().dropna()
    last_date = df.index[-1]
    wk_done = wk[wk.index <= last_date] if last_date.weekday() == 4 else wk[wk.index < last_date]
    wk10 = float(sma(wk_done, 10).iloc[-2]); wk30 = float(sma(wk_done, 30).iloc[-2])

    E = dict(
        E1_MA=nearMA(last(s10)) or nearMA(last(s20)) or nearMA(last(e20)) or nearMA(last(s50)),
        E2_BOL=nearLvl(bol),
        E3_trendline=nearLvl(utl) or (dtl is not None and close > dtl and nearLvl(dtl)),
        E4_channel=nearLvl(chanBot),
        E5_lowvol=lowVolCount >= 2,
        E6_shakeout=shake(last(s20)) or shake(last(s50)) or shake(bol) or shake(utl),
        E7_weekly=nearLvl(wk10) or nearLvl(wk30),
        E8_RSline=rsNearHigh,
        E9_mompull=momPull,
        E10_RSdown=rsDownOK)
    edges = sum(bool(x) for x in E.values())
    needEdges = max(C["minEdges"], TIER_EDGES[C["tier"]])
    needEff = min(2, needEdges) if (momStrong and momPull) else needEdges

    def min_above(cur, lvl, ref):
        if lvl is not None and lvl > ref * 1.01:
            return lvl if cur is None else min(cur, lvl)
        return cur
    atHigh = close >= hi52 * 0.97
    useProj = not (C["ignoreProj"] and atHigh)

    # Setup P
    tick = 0.01
    entryP = high + tick if C["trigger"] == "buystop" else close
    stopP = lo3 * 0.995
    riskP = entryP - stopP
    resP = None
    for lvl in (ph2[1] if ph2 else None, hi52, trl if useProj else None, chanTop if useProj else None):
        resP = min_above(resP, lvl, entryP)
    blueP = resP is None
    targetP = entryP + C["minRR"] * riskP if blueP else resP
    srcP = "3R (blue sky)" if blueP else ("swing high" if ph2 and resP == ph2[1] else "52-wk high" if resP == hi52 else "trendline" if resP == trl else "channel top")
    rrP = (targetP - entryP) / riskP if riskP > 0 else 0
    needRRP = C["minRR"] if blueP else C["minRRRes"]
    setupP = selectOK and edges >= needEff and ((not C["reqMom"]) or momRecent) and riskP > 0 and riskP / entryP <= C["maxStopPct"] and rrP >= needRRP and earnOK

    # Setup V (VCP)
    seg = C["vcpSeg"]
    def seg_range(off):
        hh = float(h.iloc[i - off - seg + 1:i - off + 1].max()); ll = float(l.iloc[i - off - seg + 1:i - off + 1].min())
        return (hh - ll) / hh
    c1, c2 = seg_range(seg * 2), seg_range(seg)
    def vcp_at(k):  # tight area ending at bar i-k
        pv = float(h.iloc[i - k - C["tightLen"] + 1:i - k + 1].max()); tl = float(l.iloc[i - k - C["tightLen"] + 1:i - k + 1].min())
        return pv, tl
    pivotV, tightLo = vcp_at(0)
    c3 = (pivotV - tightLo) / pivotV
    volDry = last(sma(v, C["tightLen"])) < last(av50)
    vcpBase = c1 <= C["maxFirst"] and c2 <= c1 * 1.05 and c3 < c2 and c3 <= C["maxLast"] and volDry and close > last(s50) and not vShape
    vcpNear = vcpBase and pivotV * 0.95 <= close < pivotV
    # yesterday's base for breakout-today
    pivY, tlY = vcp_at(1)
    c1y = (lambda off: (float(h.iloc[i-1-off-seg+1:i-1-off+1].max()) - float(l.iloc[i-1-off-seg+1:i-1-off+1].min())) / float(h.iloc[i-1-off-seg+1:i-1-off+1].max()))
    c3y = (pivY - tlY) / pivY
    vcpBaseY = c1y(seg*2) <= C["maxFirst"] and c1y(seg) <= c1y(seg*2) * 1.05 and c3y < c1y(seg) and c3y <= C["maxLast"] and last(sma(v, C["tightLen"]), 1) < last(av50, 1) and last(c, 1) > last(s50, 1)
    vcpBreakToday = vcpBaseY and close > pivY and last(v) > last(av50)
    entryV = (pivY if vcpBreakToday else pivotV) + tick
    stopV = (tlY if vcpBreakToday else tightLo) * 0.995
    riskV = entryV - stopV
    resV = None
    for lvl in (hi52, trl if useProj else None, chanTop if useProj else None):
        resV = min_above(resV, lvl, entryV)
    blueV = resV is None
    targetV = entryV + C["minRR"] * riskV if blueV else resV
    srcV = "3R (blue sky)" if blueV else ("52-wk high" if resV == hi52 else "trendline" if resV == trl else "channel top")
    rrV = (targetV - entryV) / riskV if riskV > 0 else 0
    needRRV = C["minRR"] if blueV else C["minRRRes"]
    setupV = C["useVcp"] and selectOK and (vcpNear or vcpBreakToday) and riskV > 0 and riskV / entryV <= C["maxStopPct"] and rrV >= needRRV and earnOK

    st = mkt["state"]
    tierAllowed = st == 2 or (st == 1 and C["tier"] == "Standard") or (st == 0 and C["idxMeta"] and C["tier"] == "Standard" and rsNearHigh)
    vBlock = C["blockV"] and vShape
    raw = 2 if setupV else 1 if setupP else 0
    signal = raw if (tierAllowed and not vBlock) else 0
    if raw == 2:
        entry, stop, target, rr, src = entryV, stopV, targetV, rrV, srcV
    else:
        entry, stop, target, rr, src = entryP, stopP, targetP, rrP, srcP
    risk = entry - stop
    alloc = ALLOC[C["tier"]]
    riskCap = min(alloc * C["maxStopPct"], C["aggrRisk"] if C["aggrWin"] else C["maxAcctRisk"])
    sharesA = math.floor(C["capital"] * alloc / entry) if entry > 0 else 0
    sharesR = math.floor(C["capital"] * riskCap / risk) if risk > 0 else 0
    shares = max(0, min(sharesA, sharesR))

    # data check against the TradingView screener values
    check = None
    if row is not None:
        diffs = []
        for col, ser in (("SMA20", s20), ("SMA50", s50), ("SMA200", s200)):
            tv = pd.to_numeric(row.get(col), errors="coerce")
            if tv and not math.isnan(tv):
                diffs.append(abs(last(ser) / tv - 1))
        check = max(diffs) if diffs else None

    r2 = lambda x: None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 2)
    return dict(
        symbol=sym, name=row.get("name") if row is not None else sym,
        sector=row.get("sector") if row is not None else None, industry=row.get("industry") if row is not None else None,
        date=str(df.index[-1].date()), close=r2(close),
        signal=signal, rawSetup={2: "VCP", 1: "Pullback", 0: None}[raw], marketBlocked=raw > 0 and signal == 0,
        selectOK=bool(selectOK), templateOK=bool(templateOK), template=t, rsOK=bool(rsOK), ret21=r2(ret21 * 100),
        need1M=r2(need1M * 100), mom1020=bool(mom1020), looseOK=bool(looseOK), notExt=bool(notExt), liquidOK=bool(liquidOK),
        edges=edges, needEdges=needEff, edgeList=[k for k, x in E.items() if x],
        entry=r2(entry), stop=r2(stop), target=r2(target), rr=r2(rr), targetSource=src,
        stopPct=r2(risk / entry * 100) if entry else None, shares=shares, dollarRisk=r2(shares * risk),
        positionValue=r2(shares * entry),
        vcpBase=bool(vcpBase), vcpNear=bool(vcpNear), vcpBreakToday=bool(vcpBreakToday), pivot=r2(pivotV),
        momRecent=bool(momRecent), momBars=momBars, momStrong=bool(momStrong), momPull=bool(momPull),
        rsDownPct=r2(rsDownPct * 100) if rsDownPct is not None else None, rsNearHigh=bool(rsNearHigh),
        dollarVolM=r2(dollarVol / 1e6), dolVolPref=bool(dolVolPref), stage2Start=bool(stage2Start),
        vShape=bool(vShape), pinned=bool(pinned), daysToEarn=daysToEarn, earnOK=bool(earnOK), earnWarn=bool(earnWarn),
        hi52=r2(hi52), pctFromHigh=r2((close / hi52 - 1) * 100), bol=r2(bol), dataCheckMaxDiffPct=r2(check * 100) if check is not None else None,
    )

# ───────────────────────── Report ─────────────────────────
def fmt_row(r):
    flags = []
    if r["momPull"]: flags.append("momentum pullback")
    if r["stage2Start"]: flags.append("Stage 2 start")
    if r["earnWarn"]: flags.append(f"earnings in {r['daysToEarn']}d")
    if r["vShape"]: flags.append("V-shape")
    if not r["dolVolPref"]: flags.append("<$100M/day")
    return (f"| {r['symbol']} | {r['rawSetup']} | {r['edges']} ({', '.join(e.split('_')[0] for e in r['edgeList'])}) | "
            f"{r['entry']} | {r['stop']} ({r['stopPct']}%) | {r['target']} ({r['targetSource']}) | {r['rr']} | "
            f"{r['shares']} / ${r['dollarRisk']} | {', '.join(flags) or '–'} |")

def write_report(mkt, results, outdir, universe_n, cand_n):
    os.makedirs(outdir, exist_ok=True)
    ok = [r for r in results if "error" not in r]
    setups = sorted([r for r in ok if r["rawSetup"]], key=lambda r: (-r["signal"], -r["edges"], -r["ret21"]))
    watch = sorted([r for r in ok if r["selectOK"] and not r["rawSetup"]], key=lambda r: -r["ret21"])
    s2 = [r for r in ok if r["stage2Start"]]
    lines = [f"# J Law weekly scan — {mkt['date']}", "",
             f"**Market: {mkt['label']}** — SPY {mkt['spy']} (50-day {mkt['spy50']}, 200-day {mkt['spy200']}); "
             f"10-wk {mkt['w10']} vs 40-wk {mkt['w40']}; distribution days {mkt['distCnt']}/20; "
             f"breadth >50-day {mkt['breadth50']}%, >200-day {mkt['breadth200']}%; bottom signals {mkt['bottomScore']}/3.",
             (f"Nasdaq (QQQ) {mkt['qqq']['close']} (50-day {mkt['qqq']['ma50']}, 200-day {mkt['qqq']['ma200']}) reads {mkt['qqq']['label']}; SPY alone reads {mkt.get('spyLabel', mkt['label'])}." if mkt.get("qqq") else ""),
             ("Reasons: " + "; ".join(mkt["reasons"])) if mkt["reasons"] else "", "",
             f"Universe {universe_n} → stage-1 candidates {cand_n} → analysed {len(ok)}.", ""]
    lines += ["## Setups", "", ("Market is RED: these are *would-be* setups — no entries until the market improves." if mkt["state"] == 0 else "Signals allowed for the Standard tier." if mkt["state"] == 1 else "All tiers allowed."), "",
              "| Stock | Setup | Edges | Entry | Stop | Target | R:R | Shares / risk | Flags |", "|---|---|---|---|---|---|---|---|---|"]
    lines += [fmt_row(r) for r in setups] or ["| – | none this week | | | | | | | |"]
    lines += ["", "## Watch list (pass selection, no entry yet)", "", "| Stock | Close | 1M % | Edges | Notes |", "|---|---|---|---|---|"]
    for r in watch[:25]:
        notes = []
        if r["vcpBase"]: notes.append(f"VCP base, pivot {r['pivot']}")
        if r["momRecent"]: notes.append(f"momentum move {r['momBars']}d ago")
        if r["earnWarn"]: notes.append(f"earnings {r['daysToEarn']}d")
        lines.append(f"| {r['symbol']} | {r['close']} | {r['ret21']} | {r['edges']} | {', '.join(notes) or '–'} |")
    if s2:
        lines += ["", "## Stage 2 start (watch only)", "", ", ".join(r["symbol"] for r in s2)]
    bad = [r for r in ok if r["dataCheckMaxDiffPct"] is not None and r["dataCheckMaxDiffPct"] > 1.0]
    if bad:
        lines += ["", "Data check: MAs differ >1% from TradingView for " + ", ".join(r["symbol"] for r in bad)]
    errs = [r for r in results if "error" in r]
    if errs:
        lines += ["", "Skipped: " + ", ".join(f"{r['symbol']} ({r['error']})" for r in errs)]
    lines += ["", "_Educational tool only — not financial advice._"]
    md = "\n".join(lines)
    with open(os.path.join(outdir, "jlaw_weekly_report.md"), "w") as fh: fh.write(md)
    with open(os.path.join(outdir, "jlaw_weekly_results.json"), "w") as fh:
        json.dump(dict(market=mkt, results=results), fh, indent=1, default=str)
    return md, setups, watch

# ───────────────────────── CLI ─────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["candidates", "scan"])
    ap.add_argument("--since-hours", type=float, default=12)
    ap.add_argument("--out", default="/home/claude/jlaw_out")
    ap.add_argument("--bars-dir", default=None)
    ap.add_argument("--max", type=int, default=60, help="max stage-1 candidates")
    ap.add_argument("--symbols", default=None, help="comma list to analyse instead of stage-1 output")
    a = ap.parse_args()
    scr, scr_file = load_screener(a.since_hours)
    bars = load_bars(a.since_hours, a.bars_dir)
    spy = bars.get("AMEX:SPY")
    spyRet21 = None if spy is None else float(spy["close"].iloc[-1] / spy["close"].iloc[-22] - 1)
    cands = stage1(scr, spyRet21)
    if a.mode == "candidates":
        syms = list(cands["symbol"].head(a.max))
        print(json.dumps(dict(universe=len(scr), candidates=len(cands), fetch=syms,
                              need_spy=spy is None, have_bars=sorted(set(syms) & set(bars)))))
        return
    if spy is None:
        sys.exit("AMEX:SPY daily bars are required (get_ohlcv AMEX:SPY count 3000).")
    mkt = market_state(spy, bars.get("INDEX:S5FI"), bars.get("INDEX:S5TH"))
    qqq = bars.get("NASDAQ:QQQ")
    if CFG["useNasdaq"] and qqq is not None:
        mq = market_state(qqq, bars.get("INDEX:S5FI"), bars.get("INDEX:S5TH"), name="QQQ")
        mkt["qqq"] = dict(label=mq["label"], close=mq["spy"], ma50=mq["spy50"], ma200=mq["spy200"], distCnt=mq["distCnt"], reasons=mq["reasons"])
        if mq["state"] < mkt["state"]:
            mkt["spyLabel"] = mkt["label"]
            mkt["state"], mkt["label"] = mq["state"], mq["label"]
            mkt["reasons"] = mkt["reasons"] + ["Nasdaq (QQQ): " + "; ".join(mq["reasons"])]
    rows = {r["symbol"]: r for r in scr.to_dict("records")}
    syms = a.symbols.split(",") if a.symbols else list(cands["symbol"].head(a.max))
    results = []
    for s in syms:
        if s not in bars:
            results.append(dict(symbol=s, error="no daily bars fetched")); continue
        try:
            results.append(analyse(s, bars[s], spy, mkt, rows.get(s)))
        except Exception as e:
            results.append(dict(symbol=s, error=f"{type(e).__name__}: {e}"))
    md, setups, watch = write_report(mkt, results, a.out, len(scr), len(cands))
    print(md)

if __name__ == "__main__":
    main()
