#!/usr/bin/env python3
"""J Law daily paper-trade manager.

Reads the tracker snapshot (<snap>/trades.txt + settings.txt = verbatim db_list/db_query text,
or the older ArtifactData out_dir files) and daily bars saved by
mcp-tv-get-ohlcv (tool-result files), applies the J Law trade-management rules bar by
bar since each row's lastDate, and writes:
  <out>/daily_writes.json   -> list of ArtifactData batch entries (with if_version)
  <out>/daily_ops.json      -> the same writes as db_write ops (with ifVersion), max 50 per call
  <out>/daily_summary.md    -> plain-English summary for the user
Usage: python3 jlaw_daily.py symbols --snap DIR          (prints symbols to fetch)
       python3 jlaw_daily.py run --snap DIR [--out DIR]
Educational paper-trading tool, not financial advice.
"""
import argparse, glob, json, math, os, sys
from datetime import datetime, timezone
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jlaw_scanner as S

RULES = dict(
    capital=10000.0,
    riskPct=0.005,        # 0.5% of equity per trade when shares missing
    maxPosPct=0.25,       # cap one position at 25% of equity
    minRR=3.0,            # fill must still offer >= 3R to target
    sellAtTarget=0.75,    # sell 75% at target, trail the rest
    beAtR=2.0,            # stop to breakeven once price reaches +2R
    earnCushion=0.08,     # need +8% over fill to hold through earnings
    noEntryEarnDays=7,    # no new entry if earnings within 7 calendar days
    yellowMaxInvested=0.5,# Yellow/Red: keep >= 50% cash
    planExpiryDays=14,    # a plan not triggered in 14 days expires
)
MKT_SYMS = ["AMEX:SPY", "NASDAQ:QQQ", "INDEX:S5FI", "INDEX:S5TH", "SP:SPX", "NASDAQ:NDX"]
ACTIVE = ("Planned", "Open")


def load_snap(snap):
    rows = {}
    for f in glob.glob(os.path.join(snap, "**", "trades", "*.json"), recursive=True):
        d = json.load(open(f))
        ver = d.get("version") or d.get("__version__")
        data = d.get("data", d)
        doc_id = d.get("id") or d.get("doc_id") or os.path.splitext(os.path.basename(f))[0]
        rows[doc_id] = dict(id=doc_id, version=ver, data=data)
    settings = {}
    vers = {}
    vf = os.path.join(snap, "versions.txt")   # verbatim text of the ArtifactData list results
    if os.path.exists(vf):
        import re
        for m in re.finditer(r'"([^"]+)"\s+\d+\s+bytes\s+version\s+(\d+)', open(vf).read()):
            vers[m.group(1)] = int(m.group(2))
    for k in rows:
        rows[k]["version"] = rows[k]["version"] or vers.get(k)
    for f in glob.glob(os.path.join(snap, "**", "settings", "*.json"), recursive=True):
        d = json.load(open(f))
        k = os.path.splitext(os.path.basename(f))[0]
        settings[k] = dict(version=d.get("version") or vers.get(k), data=d.get("data", d))
    # newer tools: <snap>/trades.txt and <snap>/settings.txt hold the verbatim text of db_list,
    # one JSON object per line {"data":..., "id":..., "version":...}; other lines are ignored
    for name, dest in (("trades", "rows"), ("settings", "settings")):
        p = os.path.join(snap, name + ".txt")
        if not os.path.exists(p):
            continue
        text = open(p, encoding="utf-8").read()
        docs = db_lines(text)
        want = sum(int(m) for m in __import__("re").findall(r'"count"\s*:\s*(\d+)\s*,\s*"nextCursor"', text))
        if want and want != len(docs):
            sys.exit(f"{name}.txt: the tool reported {want} documents but {len(docs)} were read — redo the snapshot")
        for d in docs:
            if dest == "rows":
                rows[d["id"]] = dict(id=d["id"], version=d.get("version"), data=d["data"])
            else:
                settings[d["id"]] = dict(version=d.get("version"), data=d["data"])
    return rows, settings


def db_lines(text):
    """Documents from db_list text: each line that parses as a JSON object with id and data."""
    out, dec, i = [], json.JSONDecoder(), 0
    while True:
        i = text.find("{", i)
        if i < 0:
            return out
        try:
            d, end = dec.raw_decode(text, i)
        except ValueError:
            i += 1
            continue
        if isinstance(d, dict) and "id" in d and isinstance(d.get("data"), dict):
            out.append(d)
        i = end


def num(x):
    try:
        return None if x is None or x == "" else float(x)
    except (TypeError, ValueError):
        return None


def sym_of(d):
    return d.get("symbol") or ""


def market(bars):
    spy = bars.get("AMEX:SPY")
    if spy is None:
        return dict(label="Unknown", state=1, reasons=["SPY bars missing"])
    mkt = S.market_state(spy, bars.get("INDEX:S5FI"), bars.get("INDEX:S5TH"))
    qqq = bars.get("NASDAQ:QQQ")
    if qqq is not None:
        mq = S.market_state(qqq, bars.get("INDEX:S5FI"), bars.get("INDEX:S5TH"), name="QQQ")
        mkt["qqqLabel"] = mq["label"]
        if mq["state"] < mkt["state"]:
            mkt["spyLabel"] = mkt["label"]
            mkt["state"], mkt["label"] = mq["state"], mq["label"]
            mkt["reasons"] = mkt["reasons"] + ["Nasdaq (QQQ): " + "; ".join(mq["reasons"])]
    return mkt


def r2(x):
    return None if x is None else round(float(x), 2)


def run(a):
    rows, settings = load_snap(a.snap)
    cap = num(settings.get("account", {}).get("data", {}).get("capital")) or RULES["capital"]
    bars = S.load_bars(a.since_hours, None)
    qsma = {}
    if a.quotes and os.path.exists(a.quotes):
        # fallback for short-history symbols whose ohlcv came back inline: one bar from
        # mcp-tv-get-symbol-data-batch columns open/high/low/close/change/SMA10, dated the last SPY bar
        day = bars["AMEX:SPY"].index[-1]
        for sym, q in json.load(open(a.quotes)).items():
            if sym in bars:
                continue
            c = float(q["close"]); prev = c / (1 + float(q.get("change") or 0) / 100)
            bars[sym] = pd.DataFrame({"open": [prev, float(q["open"])], "high": [prev, float(q["high"])],
                                      "low": [prev, float(q["low"])], "close": [prev, c], "volume": [0, 0]},
                                     index=[day - pd.tseries.offsets.BDay(1), day])
            if q.get("SMA10") is not None:
                qsma[sym] = float(q["SMA10"])
    mkt = market(bars)
    red = mkt["label"].lower().startswith("red")
    yellow = mkt["label"].lower().startswith("yellow")
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    realised = sum((num(r["data"].get("exit")) - num(r["data"].get("fill"))) * num(r["data"].get("shares"))
                   for r in rows.values() if r["data"].get("status") == "Closed"
                   and num(r["data"].get("exit")) is not None and num(r["data"].get("fill")) is not None
                   and num(r["data"].get("shares")))
    equity = cap + realised
    invested = sum(num(r["data"].get("fill")) * num(r["data"].get("shares"))
                   for r in rows.values() if r["data"].get("status") == "Open"
                   and num(r["data"].get("fill")) and num(r["data"].get("shares")))

    changes, events, warnings, new_docs = {}, [], [], {}
    lastbar = None

    def ev(kind, tick, text):
        events.append(dict(kind=kind, ticker=tick, text=text))

    # process Open first (frees cash), then Planned
    order = sorted(rows.values(), key=lambda r: (r["data"].get("status") != "Open", r["id"]))
    for r in order:
        d = dict(r["data"])
        st = d.get("status")
        if st not in ACTIVE:
            continue
        tick = d.get("ticker", r["id"])
        sym = sym_of(d)
        df = bars.get(sym)
        if df is None or df.empty:
            warnings.append(f"{tick}: no bars for '{sym or 'missing symbol'}'")
            continue
        df = df.copy()
        df["sma10"] = df["close"].rolling(10).mean()
        if sym in qsma:
            df.loc[df.index[-1], "sma10"] = qsma[sym]
        since = d.get("lastDate") or d.get("fillDate") or d.get("screened") or ""
        new = df[df.index > pd.Timestamp(since)] if since else df.tail(1)
        if new.empty:
            continue
        lastbar = max(lastbar or new.index[-1], new.index[-1])
        orig = dict(d)
        for dt, b in new.iterrows():
            day = dt.strftime("%Y-%m-%d")
            o, h, l, c, ma10 = (float(b["open"]), float(b["high"]), float(b["low"]), float(b["close"]),
                                None if pd.isna(b["sma10"]) else float(b["sma10"]))
            entry, stop, target = num(d.get("entry")), num(d.get("stop")), num(d.get("target"))
            shares = num(d.get("shares"))
            if d.get("status") == "Planned":
                if entry is None or stop is None or target is None:
                    continue                      # watch-only row: price update only
                age = (dt - pd.Timestamp(d.get("screened") or day)).days
                if c < stop and not (h >= entry):
                    d.update(status="Skipped", reason="Closed below stop before triggering")
                    ev("skip", tick, f"plan cancelled — closed {c:.2f} below the {stop:.2f} stop before it triggered")
                    break
                if h < entry:
                    if age > RULES["planExpiryDays"]:
                        d.update(status="Skipped", reason=f"Expired — not triggered in {RULES['planExpiryDays']} days")
                        ev("skip", tick, "plan expired (not triggered in 2 weeks)")
                        break
                    continue
                fillpx = o if o >= entry else entry
                rr = (target - fillpx) / (fillpx - stop) if fillpx > stop else 0
                if rr < RULES["minRR"]:
                    d.update(status="Skipped", reason=f"Triggered above plan; R:R only {rr:.1f}")
                    ev("skip", tick, f"price reached {fillpx:.2f} but R:R to target fell to {rr:.1f} — not chased")
                    break
                if red:
                    d["notes"] = (d.get("notes") or "") + f" | {day}: triggered at {fillpx:.2f} but market Red — no entry."
                    ev("blocked", tick, f"buy-stop {entry:.2f} triggered but market is Red — no entry (plan kept)")
                    continue
                ed = d.get("earnings") or ""
                if ed:
                    dte = (pd.Timestamp(ed) - dt).days
                    if 0 <= dte <= RULES["noEntryEarnDays"]:
                        ev("blocked", tick, f"triggered but earnings on {ed} (within {RULES['noEntryEarnDays']} days) — no entry")
                        continue
                if not shares:
                    shares = math.floor(min(RULES["riskPct"] * equity / (fillpx - stop),
                                            RULES["maxPosPct"] * equity / fillpx))
                if shares <= 0:
                    continue
                if yellow and invested + fillpx * shares > RULES["yellowMaxInvested"] * equity:
                    ev("blocked", tick, "triggered but would take cash below 50% in a Yellow market — no entry")
                    continue
                invested += fillpx * shares
                d.update(status="Open", fill=r2(fillpx), fillDate=day, shares=int(shares), liveStop=stop)
                ev("fill", tick, f"BOUGHT {int(shares)} @ {fillpx:.2f} (stop {stop:.2f}, target {target:.2f})")
                # fall through: manage the new position on the same bar (worst case first)
            if d.get("status") == "Open":
                fill = num(d.get("fill")); shares = num(d.get("shares"))
                live = num(d.get("liveStop")) or stop
                risk = fill - stop if stop is not None and fill > stop else None
                runner = bool(d.get("runner"))
                same_day = d.get("fillDate") == day
                # 1. stop (checked before target: worst case)
                if live is not None and l <= live:
                    px = o if (o <= live and not same_day) else live
                    why = "Breakeven stop" if live >= fill - 1e-9 else ("Stop" if live <= stop + 1e-9 else "Trailing stop")
                    if same_day:
                        why += " (same day as entry — assumed worst case)"
                    d.update(status="Closed", exit=r2(px), exitDate=day, reason=why)
                    invested -= fill * shares
                    ev("exit", tick, f"SOLD {int(shares)} @ {px:.2f} — {why}; {(px-fill)*shares:+.0f} $")
                    break
                # 2. target -> sell 75%, runner trails 10 MA with breakeven stop
                if not runner and target is not None and h >= target:
                    px = o if o >= target else target
                    sell = int(round(shares * RULES["sellAtTarget"]))
                    keep = int(shares) - sell
                    if keep <= 0 or sell <= 0:
                        sell, keep = int(shares), 0
                    d.update(status="Closed", shares=sell, exit=r2(px), exitDate=day, reason="Target")
                    invested -= fill * shares
                    ev("exit", tick, f"TARGET hit — SOLD {sell} @ {px:.2f}; {(px-fill)*sell:+.0f} $" +
                       (f"; {keep} share runner kept, stop to breakeven {fill:.2f}, trailing 10 MA" if keep else ""))
                    if keep:
                        rid = r["id"] + "-runner"
                        k = 2
                        while rid in rows or rid in new_docs:
                            rid = f"{r['id']}-runner{k}"; k += 1
                        rd = dict(orig); rd.update(d)
                        rd.update(status="Open", shares=keep, exit=None, exitDate="", reason="", runner=True,
                                  liveStop=max(live, fill), last=r2(c), lastDate=day, createdAt=now, updatedAt=now,
                                  notes=f"Runner: last {keep} shares after target sale {day}. Stop at breakeven, exit on a close below the 10 MA.")
                        new_docs[rid] = rd
                        invested += fill * keep
                    break
                # 3. runner trail: close below 10 MA
                if runner and ma10 is not None and c < ma10:
                    d.update(status="Closed", exit=r2(c), exitDate=day, reason="Trail stop (close below 10 MA)")
                    invested -= fill * shares
                    ev("exit", tick, f"SOLD runner {int(shares)} @ {c:.2f} — close below 10 MA ({ma10:.2f}); {(c-fill)*shares:+.0f} $")
                    break
                # 4. earnings rule: report before next session and cushion < 8% -> sell at close
                ed = d.get("earnings") or ""
                if ed:
                    nxt = df.index[df.index > dt]
                    nextday = nxt[0] if len(nxt) else dt + pd.tseries.offsets.BDay(1)
                    E = pd.Timestamp(ed)
                    if dt < E <= nextday and c < fill * (1 + RULES["earnCushion"]):
                        d.update(status="Closed", exit=r2(c), exitDate=day, reason="Earnings rule")
                        invested -= fill * shares
                        ev("exit", tick, f"SOLD {int(shares)} @ {c:.2f} — earnings {ed}, cushion {c/fill-1:+.1%} < 8%; {(c-fill)*shares:+.0f} $")
                        break
                    if dt < E <= nextday:
                        ev("note", tick, f"holding through earnings {ed} — cushion {c/fill-1:+.1%}")
                    if E == dt:
                        warnings.append(f"{tick}: earnings dated today ({ed}) — check whether it reports after the close")
                # 5. breakeven at +2R
                if risk and h >= fill + RULES["beAtR"] * risk and (live is None or live < fill):
                    d["liveStop"] = r2(fill)
                    ev("stop", tick, f"reached +2R — stop moved to breakeven {fill:.2f}")
        # price fields (last processed bar)
        lb = new.iloc[-1]
        prevc = df["close"][df.index < new.index[-1]]
        d.update(last=r2(lb["close"]), prev=r2(prevc.iloc[-1]) if len(prevc) else d.get("prev"),
                 lastDate=new.index[-1].strftime("%Y-%m-%d"), updatedAt=now)
        if d.get("status") == "Closed" and r["id"] + "-runner" in new_docs:
            new_docs[r["id"] + "-runner"].update(last=d["last"], prev=d["prev"], lastDate=d["lastDate"])
        if d != r["data"]:
            changes[r["id"]] = d

    # benchmarks
    bench = settings.get("benchmarks")
    bwrite = None
    if bench and "SP:SPX" in bars and "NASDAQ:NDX" in bars:
        spx, ndx = bars["SP:SPX"]["close"], bars["NASDAQ:NDX"]["close"]
        bd = dict(bench["data"])
        bd.update(asOf=spx.index[-1].strftime("%Y-%m-%d"), spxLast=r2(spx.iloc[-1]), spxPrev=r2(spx.iloc[-2]),
                  ndxLast=r2(ndx.iloc[-1]), ndxPrev=r2(ndx.iloc[-2]))
        if bd != bench["data"]:
            bwrite = dict(op="set", collection="settings", doc_id="benchmarks", data=bd, if_version=bench["version"])

    nover = [k for k in changes if not rows[k]["version"]]
    if nover or (bwrite and not bwrite["if_version"]):
        sys.exit(f"Missing versions for {nover or ['benchmarks']} — put the ArtifactData list output in <snap>/versions.txt")
    writes = [dict(op="set", collection="trades", doc_id=k, data=v, if_version=rows[k]["version"]) for k, v in changes.items()]
    writes += [dict(op="set", collection="trades", doc_id=k, data=v) for k, v in new_docs.items()]
    if bwrite:
        writes.append(bwrite)
    os.makedirs(a.out, exist_ok=True)
    json.dump(writes, open(os.path.join(a.out, "daily_writes.json"), "w"), indent=1)
    # same writes as db_write ops (newer tools): send in calls of at most 50 ops each
    ops = []
    for w in writes:
        op = dict(op="set", path=f"{w['collection']}/{w['doc_id']}", data=w["data"])
        if w.get("if_version"):
            op["ifVersion"] = int(w["if_version"])
        ops.append(op)
    json.dump(ops, open(os.path.join(a.out, "daily_ops.json"), "w"), indent=1)

    # summary
    allrows = {k: v["data"] for k, v in rows.items()}
    allrows.update(changes); allrows.update(new_docs)
    opn = [v for v in allrows.values() if v.get("status") == "Open"]
    upnl = sum((num(v["last"]) - num(v["fill"])) * num(v["shares"]) for v in opn if num(v.get("last")) and num(v.get("fill")))
    rl = sum((num(v["exit"]) - num(v["fill"])) * num(v["shares"]) for v in allrows.values()
             if v.get("status") == "Closed" and num(v.get("exit")) is not None and num(v.get("fill")) is not None and num(v.get("shares")))
    inv = sum(num(v["last"]) * num(v["shares"]) for v in opn if num(v.get("last")) and num(v.get("shares")))
    eq = cap + rl + upnl
    asof = (lastbar or (bars["AMEX:SPY"].index[-1] if "AMEX:SPY" in bars else pd.Timestamp.today())).strftime("%a %d %b %Y")
    L = [f"**J Law daily check — US close {asof}**", "",
         f"Market: **{mkt['label']}**" + (f" (SPY {mkt.get('spyLabel') or mkt['label']}, QQQ {mkt.get('qqqLabel')})" if mkt.get("qqqLabel") else "")
         + (" — no new entries." if red else ""), ""]
    acts = [e for e in events if e["kind"] in ("fill", "exit", "stop", "skip", "blocked")]
    if acts:
        L.append("What happened:")
        L += [f"- {e['ticker']}: {e['text']}" for e in acts]
    else:
        L.append("No fills, stops or targets today.")
    notes = [e for e in events if e["kind"] == "note"]
    L += [f"- {e['ticker']}: {e['text']}" for e in notes]
    if opn:
        L += ["", "Open positions:"]
        for v in sorted(opn, key=lambda v: v.get("ticker", "")):
            f_, la, sh = num(v["fill"]), num(v["last"]), num(v["shares"])
            L.append(f"- {v.get('ticker')}: {int(sh)} @ {f_:.2f}, last {la:.2f} ({la/f_-1:+.1%}, {(la-f_)*sh:+.0f} $), stop {num(v.get('liveStop')) or num(v.get('stop')):.2f}"
                     + (" — runner, trailing 10 MA" if v.get("runner") else f", target {num(v.get('target')):.2f}"))
    waiting = [v for v in allrows.values() if v.get("status") == "Planned" and num(v.get("entry"))]
    if waiting:
        L += ["", "Waiting to trigger: " + ", ".join(f"{v.get('ticker')} {num(v['entry']):.2f}" for v in sorted(waiting, key=lambda v: v.get("ticker", "")))]
    L += ["", f"Account: equity ≈ ${eq:,.0f} ({eq/cap-1:+.1%}), realised {rl:+,.0f} $, unrealised {upnl:+,.0f} $, cash ≈ {1-inv/eq:.0%}."]
    if bwrite:
        bd = bwrite["data"]
        L.append(f"Since {bd['baseDate']}: S&P 500 {bd['spxLast']/bd['spxBase']-1:+.1%}, Nasdaq 100 {bd['ndxLast']/bd['ndxBase']-1:+.1%}.")
    if warnings:
        L += ["", "Checks: " + "; ".join(warnings)]
    md = "\n".join(L)
    open(os.path.join(a.out, "daily_summary.md"), "w").write(md)
    print(md)
    print(f"\n[{len(writes)} writes -> {os.path.join(a.out, 'daily_writes.json')}]", file=sys.stderr)


def symbols(a):
    rows, _ = load_snap(a.snap)
    syms = sorted({sym_of(r["data"]) for r in rows.values() if r["data"].get("status") in ACTIVE and sym_of(r["data"])})
    missing = sorted(r["data"].get("ticker", r["id"]) for r in rows.values()
                     if r["data"].get("status") in ACTIVE and not sym_of(r["data"]))
    print(json.dumps(dict(market=MKT_SYMS, positions=syms, missing_symbol=missing)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["symbols", "run"])
    ap.add_argument("--snap", default="/home/claude/jlaw_snap")
    ap.add_argument("--out", default="/home/claude/jlaw_out")
    ap.add_argument("--since-hours", type=float, default=6)
    ap.add_argument("--quotes", default="/home/claude/jlaw_snap/quotes.json")
    a = ap.parse_args()
    symbols(a) if a.mode == "symbols" else run(a)
