#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║   ALPACA PAPER TRADER — runs earnings_live.py and trades its BUY picks       ║
╚══════════════════════════════════════════════════════════════════════════════╝

HOW IT TRADES (lines up with the model's label: 1-day close→close reaction vs SPY)
  • Reports BEFORE the open (BMO) on day D → buy near the close the trading day before D,
                                             sell near the close on D
  • Reports AFTER the close (AMC) on day D → buy near the close on D,
                                             sell near the close the next trading day
  • Timing unknown                         → buy the trading day before D,
                                             sell the trading day after D (covers both)
  Which ones: each week it buys only the TRADES_PER_WEEK highest-scored plays (default 2) that
  score at least MIN_PROB. Every run ranks today's candidates against the rest of the week's
  scheduled reports, so a better pick later in the week keeps its slot.
  Every closed trade logs its return vs SPY over the same window, so you get the
  model's real hit rate (beat SPY by >= 2%) automatically.

RUNNING ON GITHUB ACTIONS (PC can be off)
  Keys come from the repo's Secrets, ledger/logs are saved to trader_data/ in the repo.
  Don't paste keys into this file if it's in a public repo. See .github/workflows/trade.yml.

SETUP ON YOUR PC
  1. Paste your PAPER keys below (or set env vars APCA_API_KEY_ID / APCA_API_SECRET_KEY)
  2. python alpaca_trader.py test               <- checks keys, model, script (no orders)
  3. python alpaca_trader.py run --dry-run      <- full scan, shows what it WOULD trade
  4. python alpaca_trader.py install-schedule   <- runs itself every weekday at 9:00 AM
     (starts early so the scan is done in time even on 1 PM ET half-days; it then waits
      hidden in the background until ~20 min before the close to trade)

COMMANDS
  run                   scan -> wait until ~20 min before close -> sell due exits -> buy today's entries
      --now             trade immediately instead of waiting for the close window
      --dry-run         no orders, no ledger changes (on weekends/after hours previews next trading day)
      --days-ahead N    calendar window to scan (default 6)
  status                account, open bot positions, trade history + hit rate
  flatten [--yes]       cancel all orders + close ALL positions in the paper account
  test                  connectivity + setup check, no orders
  install-schedule      Windows scheduled task, weekdays (default --time 09:00 local)
  remove-schedule       delete the scheduled task

FILES (PC: C:\\Users\\<you>\\earnings_trader | GitHub: trader_data/ in the repo)
  ledger.json           every trade the bot opened and where it stands
  trade_history.csv     closed trades: entry/exit, P&L, return vs SPY, hit
  signals\\DATE.csv      what the model scored each run
  logs\\DATE_run.log     full output of each run (check here for scheduled runs)
"""

import argparse
import bisect
import csv
import glob
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
import traceback
from datetime import date, timedelta

import pandas as pd
import requests

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════
ALPACA_KEY    = os.getenv("APCA_API_KEY_ID")     or "PASTE_PAPER_KEY_ID_HERE"
ALPACA_SECRET = os.getenv("APCA_API_SECRET_KEY") or "PASTE_PAPER_SECRET_KEY_HERE"

TRADING_URL = "https://paper-api.alpaca.markets"   # paper only: the script refuses anything else
DATA_URL    = "https://data.alpaca.markets"

EARNINGS_LIVE_PATH = os.getenv("EARNINGS_LIVE_PATH") or ""   # blank = newest earnings_live*.py next to this script / Downloads / home
MODEL_PATH         = os.getenv("EARNINGS_MODEL_PATH") or r"C:\Users\aidan\earnings_model.pkl"  # falls back to earnings_model.pkl next to this script

# API keys that earnings_live.py uses. If these env vars are set (e.g. GitHub Secrets),
# they're injected into earnings_live at import, so the file itself never needs real keys.
INJECT_KEYS = ["ALPHA_VANTAGE_KEY", "OPENROUTER_API_KEY", "FMP_API_KEY", "NEWSAPI_KEY",
               "NEWS_API_KEY", "POLYGON_API_KEY"]

TRADES_PER_WEEK      = 2       # buy only the week's top-N scored earnings plays (Mon-Fri)
MIN_PROB             = 0.20    # ...and only if the model scores them at least this high.
                               # A typical stock scores ~0.14 with this model, so 0.20 = clearly above average.
                               # Set MIN_PROB = None to use the model's own threshold instead.
POSITION_PCT         = 0.10    # each new trade = 10% of account equity
MAX_OPEN_POSITIONS   = 8       # max bot positions held at once
MIN_ORDER_USD        = 25.0    # don't bother with orders smaller than this
SKIP_DATE_FLAGGED    = True    # skip picks where Nasdaq vs yfinance dates disagree (nobody's there to verify)
SKIP_LIMITED_DATA    = False   # LIMITED DATA picks still trade (warning, not a skip)
SCAN_DAYS_AHEAD      = 6       # covers weekends + holidays
MINUTES_BEFORE_CLOSE = 20      # orders go in this many minutes before the close
MIN_MINUTES_LEFT     = 3       # no new buys with less than this left before the close
TASK_NAME            = "EarningsPaperTrader"
# ══════════════════════════════════════════════════════════════════════════════

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.getenv("TRADER_DATA_DIR") or os.path.join(os.path.expanduser("~"), "earnings_trader")
LOG_DIR     = os.path.join(DATA_DIR, "logs")
SIGNAL_DIR  = os.path.join(DATA_DIR, "signals")
LEDGER_PATH = os.path.join(DATA_DIR, "ledger.json")
HISTORY_CSV = os.path.join(DATA_DIR, "trade_history.csv")
LOCK_PATH   = os.path.join(DATA_DIR, "run.lock")

ACTIVE      = ("entry_submitted", "open", "exit_submitted")
DEAD_ORDER  = {"canceled", "expired", "rejected", "done_for_day", "stopped", "suspended"}
HISTORY_COLS = ["symbol", "earnings_date", "timing", "prob", "entry_day", "exit_day",
                "qty", "entry_price", "exit_price", "pnl_usd", "return_pct",
                "spy_return_pct", "alpha_pct", "hit", "note"]


# ══════════════════════════════════════════════════════════════════════════════
# SMALL HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def clean_str(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and math.isnan(v):
        return ""
    s = str(v).strip()
    return "" if s.lower() in ("nan", "none") else s


def to_alpaca(sym: str) -> str:
    return str(sym).strip().upper().replace("-", ".")


def money(x) -> str:
    try:
        return f"${float(x):,.2f}"
    except Exception:
        return str(x)


def norm_timing(raw) -> str:
    s = clean_str(raw).lower()
    if "pre" in s or "bmo" in s or "before" in s:
        return "BMO"
    if "after" in s or "amc" in s or "post" in s:
        return "AMC"
    return "UNKNOWN"


def as_date(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if type(v) is date:
        return v
    try:
        ts = pd.Timestamp(v)
        return None if pd.isna(ts) else ts.date()
    except Exception:
        return None


# ══════════════════════════════════════════════════════════════════════════════
# LOGGING (console + file, survives pythonw where there is no console)
# ══════════════════════════════════════════════════════════════════════════════

class _Tee:
    encoding = "utf-8"

    def __init__(self, stream, fh):
        self.stream, self.fh = stream, fh

    def write(self, s):
        if self.stream is not None:
            try:
                self.stream.write(s)
            except UnicodeEncodeError:
                try:
                    self.stream.write(s.encode("ascii", "replace").decode("ascii"))
                except Exception:
                    pass
            except Exception:
                pass
        try:
            self.fh.write(s)
        except Exception:
            pass
        return len(s)

    def flush(self):
        for x in (self.stream, self.fh):
            try:
                if x is not None:
                    x.flush()
            except Exception:
                pass

    def isatty(self):
        return False


def start_log(tag: str) -> str:
    os.makedirs(LOG_DIR, exist_ok=True)
    path = os.path.join(LOG_DIR, f"{pd.Timestamp.now():%Y-%m-%d}_{tag}.log")
    fh = open(path, "a", encoding="utf-8", buffering=1)
    sys.stdout = _Tee(sys.__stdout__, fh)
    sys.stderr = _Tee(sys.__stderr__, fh)
    print(f"\n{'=' * 70}\n {tag.upper()}  {pd.Timestamp.now():%Y-%m-%d %H:%M:%S} local\n{'=' * 70}")
    return path


# ══════════════════════════════════════════════════════════════════════════════
# ALPACA REST CLIENT (paper only)
# ══════════════════════════════════════════════════════════════════════════════

class AlpacaError(Exception):
    pass


class Alpaca:
    def __init__(self):
        if not TRADING_URL.startswith("https://paper-api.alpaca.markets"):
            raise SystemExit("[SAFETY] TRADING_URL is not Alpaca's paper endpoint. Refusing to run.")
        if "PASTE" in ALPACA_KEY or "PASTE" in ALPACA_SECRET:
            raise SystemExit("[SETUP] Paste your Alpaca PAPER keys at the top of the script "
                             "(or set APCA_API_KEY_ID / APCA_API_SECRET_KEY).")
        self.s = requests.Session()
        self.s.headers.update({"APCA-API-KEY-ID": ALPACA_KEY,
                               "APCA-API-SECRET-KEY": ALPACA_SECRET})

    def _call(self, method, url, ok404=False, **kw):
        last = None
        for attempt in range(4):
            try:
                r = self.s.request(method, url, timeout=20, **kw)
            except requests.RequestException as e:
                last = e
                time.sleep(2 * (attempt + 1))
                continue
            if r.status_code == 404 and ok404:
                return None
            if r.status_code == 429 or r.status_code >= 500:
                last = f"{r.status_code} {r.text[:200]}"
                time.sleep(2 * (attempt + 1))
                continue
            if r.status_code in (401, 403) and "/v2/account" in url:
                raise AlpacaError("Alpaca rejected the keys (401/403). Make sure they're PAPER keys "
                                  "from the Paper Trading dashboard, not live keys.")
            if not r.ok:
                raise AlpacaError(f"{method} {url.split('.markets')[-1]} -> {r.status_code}: {r.text[:300]}")
            return r.json() if r.text.strip() else {}
        raise AlpacaError(f"{method} {url} failed after retries: {last}")

    def _t(self, method, path, **kw):
        return self._call(method, TRADING_URL + path, **kw)

    def account(self):              return self._t("GET", "/v2/account")
    def clock(self):                return self._t("GET", "/v2/clock")
    def position(self, sym):        return self._t("GET", f"/v2/positions/{sym}", ok404=True)
    def asset(self, sym):           return self._t("GET", f"/v2/assets/{sym}", ok404=True)
    def order(self, oid):           return self._t("GET", f"/v2/orders/{oid}", ok404=True)
    def cancel_all(self):           return self._t("DELETE", "/v2/orders")
    def close_all(self):            return self._t("DELETE", "/v2/positions", params={"cancel_orders": "true"})

    def calendar(self, start, end):
        return self._t("GET", "/v2/calendar", params={"start": str(start), "end": str(end)})

    def positions(self) -> dict:
        return {p["symbol"]: p for p in (self._t("GET", "/v2/positions") or [])}

    def order_by_cid(self, cid):
        return self._t("GET", "/v2/orders:by_client_order_id",
                       params={"client_order_id": cid}, ok404=True)

    def submit(self, body: dict):
        try:
            return self._t("POST", "/v2/orders", json=body)
        except AlpacaError as e:
            # same client_order_id already went through (retry / double run): reuse it
            if "unique" in str(e).lower() and body.get("client_order_id"):
                existing = self.order_by_cid(body["client_order_id"])
                if existing:
                    return existing
            raise

    def latest_price(self, sym):
        try:
            d = self._call("GET", f"{DATA_URL}/v2/stocks/{sym}/trades/latest", params={"feed": "iex"})
            p = float(((d or {}).get("trade") or {}).get("p") or 0)
            if p > 0:
                return p
        except Exception:
            pass
        try:
            import yfinance as yf
            p = float(yf.Ticker(sym.replace(".", "-")).fast_info["last_price"])
            return p if p > 0 else None
        except Exception:
            return None


# ══════════════════════════════════════════════════════════════════════════════
# TRADING CALENDAR + ENTRY/EXIT PLANNING
# ══════════════════════════════════════════════════════════════════════════════

class TradingCalendar:
    def __init__(self, api, today: date):
        rows = api.calendar(today - timedelta(days=20), today + timedelta(days=45)) or []
        self.days = sorted(date.fromisoformat(r["date"]) for r in rows)

    def is_trading(self, d):
        i = bisect.bisect_left(self.days, d)
        return i < len(self.days) and self.days[i] == d

    def before(self, d):        # last trading day strictly before d
        i = bisect.bisect_left(self.days, d)
        return self.days[i - 1] if i > 0 else None

    def on_or_before(self, d):
        i = bisect.bisect_right(self.days, d)
        return self.days[i - 1] if i > 0 else None

    def after(self, d):         # first trading day strictly after d
        i = bisect.bisect_right(self.days, d)
        return self.days[i] if i < len(self.days) else None

    def on_or_after(self, d):
        i = bisect.bisect_left(self.days, d)
        return self.days[i] if i < len(self.days) else None


def plan_trade(cal: TradingCalendar, earn: date, timing: str):
    """(entry_day, exit_day): hold from the close before the reaction to the close of the reaction day."""
    if earn is None:
        return None, None
    if timing == "BMO":
        return cal.before(earn), cal.on_or_after(earn)
    if timing == "AMC":
        return cal.on_or_before(earn), cal.after(earn)
    return cal.before(earn), cal.after(earn)


# ══════════════════════════════════════════════════════════════════════════════
# LEDGER / HISTORY / LOCK
# ══════════════════════════════════════════════════════════════════════════════

def load_ledger() -> list:
    if not os.path.exists(LEDGER_PATH):
        return []
    with open(LEDGER_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_ledger(ledger: list):
    os.makedirs(DATA_DIR, exist_ok=True)
    tmp = LEDGER_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(ledger, f, indent=2, default=str)
    os.replace(tmp, LEDGER_PATH)


def append_history(t: dict):
    os.makedirs(DATA_DIR, exist_ok=True)
    new = not os.path.exists(HISTORY_CSV)
    with open(HISTORY_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HISTORY_COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({
            "symbol": t["symbol"], "earnings_date": t["earnings_date"], "timing": t["timing"],
            "prob": t.get("prob"), "entry_day": t.get("entry_day"),
            "exit_day": t.get("exit_day_actual") or t.get("exit_day"),
            "qty": t.get("qty"), "entry_price": t.get("entry_price"), "exit_price": t.get("exit_price"),
            "pnl_usd": t.get("pnl"), "return_pct": t.get("return_pct"),
            "spy_return_pct": t.get("spy_return_pct"), "alpha_pct": t.get("alpha_pct"),
            "hit": t.get("hit"), "note": t.get("note", ""),
        })


class RunLock:
    def __enter__(self):
        os.makedirs(DATA_DIR, exist_ok=True)
        if os.path.exists(LOCK_PATH) and time.time() - os.path.getmtime(LOCK_PATH) > 10 * 3600:
            os.remove(LOCK_PATH)   # stale lock from a crashed run
        try:
            self.fd = os.open(LOCK_PATH, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise SystemExit(f"[LOCK] Another run is in progress. If not, delete {LOCK_PATH}")
        os.write(self.fd, str(os.getpid()).encode())
        return self

    def __exit__(self, *exc):
        try:
            os.close(self.fd)
            os.remove(LOCK_PATH)
        except Exception:
            pass
        return False


# ══════════════════════════════════════════════════════════════════════════════
# MODEL: import earnings_live.py and score only events whose entry is today
# ══════════════════════════════════════════════════════════════════════════════

def _search_dirs():
    home = os.path.expanduser("~")
    return [BASE_DIR, os.path.join(home, "Downloads"), home]


def _newest(patterns):
    hits = []
    for d in _search_dirs():
        for p in patterns:
            hits += [h for h in glob.glob(os.path.join(d, p)) if os.path.isfile(h)]
    return max(hits, key=os.path.getmtime) if hits else None


def locate_live_script() -> str:
    if EARNINGS_LIVE_PATH and os.path.exists(EARNINGS_LIVE_PATH):
        return EARNINGS_LIVE_PATH
    p = _newest(["earnings_live*.py"])
    if not p:
        raise RuntimeError("Couldn't find earnings_live.py. Set EARNINGS_LIVE_PATH at the top.")
    return p


def locate_model() -> str:
    if MODEL_PATH and os.path.exists(MODEL_PATH):
        return MODEL_PATH
    p = _newest(["earnings_model.pkl"])   # exact name only: never auto-pick a different model
    if not p:
        raise RuntimeError("Couldn't find earnings_model.pkl. Set MODEL_PATH at the top.")
    return p


def load_live_module(path: str):
    spec = importlib.util.spec_from_file_location("earnings_live", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["earnings_live"] = mod
    spec.loader.exec_module(mod)
    injected = []
    for name in INJECT_KEYS:
        if os.getenv(name) and hasattr(mod, name):
            setattr(mod, name, os.getenv(name))
            injected.append(name)
    if injected:
        print(f"[KEYS] from environment: {', '.join(injected)}")
    need =["load_model", "get_all_symbols", "get_upcoming_earnings_calendar", "score_upcoming"]
    missing = [n for n in need if not hasattr(mod, n)]
    if missing:
        raise RuntimeError(f"{os.path.basename(path)} has no {missing}. Its structure changed; "
                           f"the trader needs those four functions.")
    return mod


def scan_for_entries(today: date, cal: TradingCalendar, days_ahead: int):
    script, model = locate_live_script(), locate_model()
    print(f"[MODEL] script: {script}")
    print(f"[MODEL] model:  {model}")
    mod = load_live_module(script)
    pipeline, features, report = mod.load_model(model)
    report = report or {}
    threshold = float(report.get("optimal_threshold", 0.5))

    symbols = mod.get_all_symbols()
    if len(symbols) < 1000:
        print(f"[WARN] Only {len(symbols)} symbols loaded. The NASDAQ list was probably blocked, "
              f"so coverage is reduced.")
    upcoming = mod.get_upcoming_earnings_calendar(symbols, days_ahead=days_ahead)
    if upcoming is None or len(upcoming) == 0:
        print("[SCAN] No upcoming earnings in the window.")
        return pd.DataFrame(), threshold
    if "time" not in upcoming.columns:
        print("[WARN] Calendar came from the yfinance fallback (Nasdaq calendar blocked?). "
              "Coverage is limited and report timing is unknown.")

    up = upcoming.copy()
    up["_timing"] = up["time"].map(norm_timing) if "time" in up.columns else "UNKNOWN"
    plans = [plan_trade(cal, as_date(d), t) for d, t in zip(up["earnings_date"], up["_timing"])]
    up["_entry"] = [p[0] for p in plans]
    up["_exit"] = [p[1] for p in plans]
    # score everything that would be bought between today and the end of this week,
    # so today's candidates can be ranked against the rest of the week's
    week_end = max(d for d in cal.days if d.isocalendar()[:2] == today.isocalendar()[:2])
    todays = up[up["_entry"].map(lambda d: d is not None and today <= d <= week_end)]
    n_today = int((todays["_entry"] == today).sum())
    print(f"[SCAN] {len(up)} events in the next {days_ahead}d -> {len(todays)} enter between {today} "
          f"and {week_end} ({n_today} today)")
    if todays.empty:
        return pd.DataFrame(), threshold

    preds = mod.score_upcoming(pipeline, features, todays[list(upcoming.columns)].copy(), report)
    if preds is None or len(preds) == 0:
        print("[SCAN] Nothing survived scoring (market cap floor / data errors).")
        return pd.DataFrame(), threshold

    info = {(str(s), str(d)): (t, e, x) for s, d, t, e, x in
            zip(todays["symbol"], todays["earnings_date"], todays["_timing"], todays["_entry"], todays["_exit"])}
    preds = preds.copy()
    got = [info.get((str(s), str(d)), ("UNKNOWN", None, None))
           for s, d in zip(preds["Symbol"], preds["Earnings Date"])]
    preds["Timing"] = [g[0] for g in got]
    preds["Entry Day"] = [g[1] for g in got]
    preds["Exit Day"] = [g[2] for g in got]
    preds["Positive Prob"] = pd.to_numeric(preds["Positive Prob"], errors="coerce")
    floor = threshold if MIN_PROB is None else float(MIN_PROB)
    preds["Threshold"] = floor
    preds["Is Buy"] = preds["Positive Prob"] >= floor
    preds = preds.sort_values("Positive Prob", ascending=False)

    os.makedirs(SIGNAL_DIR, exist_ok=True)
    preds.to_csv(os.path.join(SIGNAL_DIR, f"{today}.csv"), index=False)

    cols = [c for c in ["Symbol", "Earnings Date", "Timing", "Positive Prob", "Market Cap ($B)",
                        "Exit Day", "Is Buy", "Date Flag", "Data Flag"] if c in preds.columns]
    print(f"\n[SCAN] Scored {len(preds)} | floor {floor:.3f} (model threshold {threshold:.3f}) | "
          f"{int(preds['Is Buy'].sum())} above the floor")
    with pd.option_context("display.width", 160, "display.max_columns", None):
        print(preds[cols].to_string(index=False))
    return preds, threshold


def pick_entries(preds: pd.DataFrame, ledger: list, held: set, today: date, api=None):
    """Rank this week's remaining candidates; buy today only those in the week's top slots."""
    picks, skipped, ranked = [], [], []
    active_syms = {t["symbol"] for t in ledger if t["status"] in ACTIVE}
    week = today.isocalendar()[:2]
    used = sum(1 for t in ledger if t.get("entry_day") and t["status"] != "entry_failed"
               and date.fromisoformat(t["entry_day"]).isocalendar()[:2] == week)
    slots = max(TRADES_PER_WEEK - used, 0)
    for _, r in preds.iterrows():
        if len(ranked) >= slots:
            break   # preds is sorted best-first, so ranked holds the week's top picks
        if not bool(r["Is Buy"]):
            continue
        sym = str(r["Symbol"]).strip().upper()
        date_flag = clean_str(r.get("Date Flag"))
        data_flag = clean_str(r.get("Data Flag"))
        if SKIP_DATE_FLAGGED and date_flag:
            skipped.append((sym, "date mismatch flag"))
            continue
        if SKIP_LIMITED_DATA and data_flag:
            skipped.append((sym, "limited data flag"))
            continue
        if sym in active_syms or to_alpaca(sym) in held:
            skipped.append((sym, "already holding it"))
            continue
        if as_date(r["Exit Day"]) is None:
            skipped.append((sym, "no exit day on calendar"))
            continue
        if api is not None:
            a = api.asset(to_alpaca(sym))
            if not a or not a.get("tradable") or a.get("status") != "active":
                skipped.append((sym, "not tradable on Alpaca"))
                continue
        ranked.append({
            "symbol": sym, "alpaca_symbol": to_alpaca(sym),
            "earnings_date": str(as_date(r["Earnings Date"])), "timing": r["Timing"],
            "prob": round(float(r["Positive Prob"]), 4), "threshold": float(r["Threshold"]),
            "entry_day": as_date(r["Entry Day"]), "exit_day": str(r["Exit Day"]), "data_flag": data_flag,
        })

    print(f"[WEEK] {used}/{TRADES_PER_WEEK} trades already made this week -> {slots} slot(s) left")
    for p in ranked:
        when = "TODAY" if p["entry_day"] == today else f"reserved, buys {p['entry_day']}"
        print(f"  top pick: {p['symbol']:6s} prob {p['prob']:.3f}  {p['timing']} {p['earnings_date']}  ({when})")
        if p["entry_day"] == today:
            picks.append({k: v for k, v in p.items() if k != "entry_day"})
    if slots and not ranked:
        print("  nothing above the floor this week (yet)")
    return picks, skipped


# ══════════════════════════════════════════════════════════════════════════════
# ORDER MANAGEMENT
# ══════════════════════════════════════════════════════════════════════════════

def finalize_closed(t: dict, o: dict):
    t["status"] = "closed"
    t["exit_price"] = float(o.get("filled_avg_price") or 0)
    t["exit_day_actual"] = str(as_date(o.get("filled_at")) or t.get("exit_day"))
    qty = float(o.get("filled_qty") or t.get("qty") or 0)
    entry = float(t.get("entry_price") or 0)
    if entry > 0 and t["exit_price"] > 0:
        t["pnl"] = round((t["exit_price"] - entry) * qty, 2)
        t["return_pct"] = round((t["exit_price"] / entry - 1) * 100, 2)
        if t.get("entry_spy") and t.get("exit_spy"):
            spy = (float(t["exit_spy"]) / float(t["entry_spy"]) - 1) * 100
            t["spy_return_pct"] = round(spy, 2)
            t["alpha_pct"] = round(t["return_pct"] - spy, 2)
            t["hit"] = bool(t["alpha_pct"] >= 2.0)
    append_history(t)
    print(f"  [CLOSED] {t['symbol']:6s} {t.get('return_pct', '?')}% "
          f"(vs SPY {t.get('alpha_pct', '?')}%)  P&L {money(t.get('pnl', 0))}")


def reconcile(api: Alpaca, ledger: list):
    """Sync the ledger with what actually happened at Alpaca."""
    if not any(t["status"] in ACTIVE for t in ledger):
        return
    positions = api.positions()
    for t in ledger:
        st = t["status"]
        if st == "entry_submitted":
            o = api.order(t["entry_order_id"])
            if not o:
                continue
            fq = float(o.get("filled_qty") or 0)
            if o["status"] == "filled" or (o["status"] in DEAD_ORDER and fq > 0):
                t["status"] = "open"
                t["qty"] = o["filled_qty"]
                t["entry_price"] = float(o["filled_avg_price"])
                print(f"  [FILLED] BUY {t['symbol']:6s} {t['qty']} @ {money(t['entry_price'])}")
            elif o["status"] in DEAD_ORDER:
                t["status"] = "entry_failed"
                t["note"] = f"entry order {o['status']}"
                print(f"  [NOFILL] {t['symbol']} entry order {o['status']}")
        elif st == "exit_submitted":
            o = api.order(t["exit_order_id"])
            if not o:
                continue
            fq = float(o.get("filled_qty") or 0)
            if o["status"] == "filled":
                finalize_closed(t, o)
            elif o["status"] in DEAD_ORDER:
                t["status"] = "open"
                if fq > 0:
                    t["qty"] = f"{max(float(t['qty']) - fq, 0):.9f}".rstrip("0").rstrip(".")
                    t["note"] = (t.get("note", "") + f" partial exit {fq};").strip()
                print(f"  [RETRY] {t['symbol']} exit order {o['status']} -> will sell again")
        elif st == "open":
            if t["alpaca_symbol"] not in positions:
                t["status"] = "closed_external"
                t["note"] = (t.get("note", "") + " position gone (sold manually?)").strip()
                print(f"  [GONE] {t['symbol']} no longer in the account, marked closed_external")


def place_exits(api: Alpaca, ledger: list, today: date, overdue_only: bool, dry: bool) -> int:
    sent = 0
    spy = None
    for t in ledger:
        if t["status"] != "open":
            continue
        exit_day = date.fromisoformat(t["exit_day"])
        if overdue_only and not exit_day < today:
            continue
        if not overdue_only and exit_day > today:
            continue
        pos = api.position(t["alpaca_symbol"])
        if not pos:
            t["status"] = "closed_external"
            continue
        qty = t["qty"] if float(t["qty"]) < float(pos["qty"]) else pos["qty"]
        tag = "OVERDUE " if exit_day < today else ""
        if dry:
            print(f"  [DRY] would SELL {t['symbol']:6s} qty {qty} ({tag}exit day {exit_day})")
            sent += 1
            continue
        if spy is None:
            spy = api.latest_price("SPY")
        body = {"symbol": t["alpaca_symbol"], "qty": str(qty), "side": "sell", "type": "market",
                "time_in_force": "day", "client_order_id": f"earnx-{t['symbol']}-{t['earnings_date']}-{today}"}
        try:
            o = api.submit(body)
        except AlpacaError as e:
            print(f"  [ERROR] sell {t['symbol']}: {e}")
            continue
        t["status"] = "exit_submitted"
        t["exit_order_id"] = o["id"]
        t["exit_spy"] = spy
        print(f"  [SELL] {tag}{t['symbol']:6s} qty {qty} (market, earnings {t['earnings_date']} {t['timing']})")
        sent += 1
    return sent


def place_entries(api: Alpaca, ledger: list, picks: list, today: date, dry: bool) -> int:
    if not picks:
        return 0
    acct = api.account()
    equity, cash = float(acct["equity"]), float(acct["cash"])
    slots = MAX_OPEN_POSITIONS - sum(1 for t in ledger if t["status"] in ACTIVE)
    per_trade = equity * POSITION_PCT
    spy = api.latest_price("SPY")
    sent = 0
    for p in picks:
        if slots <= 0:
            print(f"  [SKIP] {p['symbol']}: already at MAX_OPEN_POSITIONS ({MAX_OPEN_POSITIONS})")
            continue
        budget = min(per_trade, cash * 0.98)
        if budget < MIN_ORDER_USD:
            print(f"  [SKIP] {p['symbol']}: only {money(cash)} cash left")
            break
        a = api.asset(p["alpaca_symbol"])
        if not a or not a.get("tradable") or a.get("status") != "active":
            print(f"  [SKIP] {p['symbol']}: not tradable on Alpaca")
            continue
        body = {"symbol": a["symbol"], "side": "buy", "type": "market", "time_in_force": "day",
                "client_order_id": f"earn-{p['symbol']}-{p['earnings_date']}"}
        if a.get("fractionable"):
            body["notional"] = f"{budget:.2f}"
            est, size = budget, money(budget)
        else:
            px = api.latest_price(a["symbol"])
            if not px:
                print(f"  [SKIP] {p['symbol']}: no price to size a whole-share order")
                continue
            qty = int(budget // px)
            if qty < 1:
                print(f"  [SKIP] {p['symbol']}: one share ({money(px)}) is over the {money(budget)} budget")
                continue
            body["qty"] = str(qty)
            est, size = qty * px, f"{qty} sh (~{money(qty * px)})"
        flag = f"  {p['data_flag']}" if p.get("data_flag") else ""
        if dry:
            print(f"  [DRY] would BUY {p['symbol']:6s} {size}  prob {p['prob']:.3f}  "
                  f"{p['timing']} {p['earnings_date']} -> sell {p['exit_day']}{flag}")
        else:
            try:
                o = api.submit(body)
            except AlpacaError as e:
                print(f"  [ERROR] buy {p['symbol']}: {e}")
                continue
            ledger.append({**p, "status": "entry_submitted", "entry_day": str(today),
                           "entry_order_id": o["id"], "client_order_id": body["client_order_id"],
                           "order_size": size, "entry_spy": spy,
                           "submitted_at": str(pd.Timestamp.now())})
            print(f"  [BUY] {p['symbol']:6s} {size}  prob {p['prob']:.3f}  "
                  f"{p['timing']} {p['earnings_date']} -> sell {p['exit_day']}{flag}")
        slots -= 1
        cash -= est
        sent += 1
    return sent


def minutes_to_close(clock) -> float:
    return (pd.Timestamp(clock["next_close"]) - pd.Timestamp(clock["timestamp"])).total_seconds() / 60


def wait_for_trade_window(api: Alpaca, today: date):
    while True:
        c = api.clock()
        now = pd.Timestamp(c["timestamp"])
        if not c["is_open"]:
            nxt = pd.Timestamp(c["next_open"])
            if nxt.date() == today and nxt > now:
                secs = (nxt - now).total_seconds()
                print(f"[WAIT] Market opens in {secs / 60:.0f} min")
                time.sleep(min(secs + 5, 900))
                continue
            return c
        left = minutes_to_close(c)
        if left <= MINUTES_BEFORE_CLOSE:
            return c
        target = pd.Timestamp(c["next_close"]) - pd.Timedelta(minutes=MINUTES_BEFORE_CLOSE)
        print(f"[WAIT] {left:.0f} min to the close, trading at {target:%H:%M} ET")
        time.sleep(min((left - MINUTES_BEFORE_CLOSE) * 60, 600))


def print_account(acct):
    print(f"[ACCOUNT] paper #{str(acct.get('account_number', '?'))[-4:]}  status {acct.get('status')}  "
          f"equity {money(acct.get('equity'))}  cash {money(acct.get('cash'))}")


# ══════════════════════════════════════════════════════════════════════════════
# COMMANDS
# ══════════════════════════════════════════════════════════════════════════════

def cmd_run(args):
    dry = args.dry_run
    start_log("dryrun" if dry else "run")
    with RunLock():
        api = Alpaca()
        acct = api.account()
        print_account(acct)
        if acct.get("trading_blocked") or acct.get("account_blocked"):
            print("[STOP] Alpaca says trading is blocked on this account.")
            return

        clock = api.clock()
        today = pd.Timestamp(clock["timestamp"]).date()
        cal = TradingCalendar(api, today)
        if dry and (not cal.is_trading(today) or
                    (not clock["is_open"] and pd.Timestamp(clock["next_open"]).date() > today)):
            today = cal.after(today)
            print(f"[DRY] Market's closed, previewing the next session: {today}")
        elif not cal.is_trading(today):
            print(f"[CLOSED] {today} isn't a trading day. Nothing to do.")
            return
        print(f"[DATE] {today} (ET)  market {'OPEN' if clock['is_open'] else 'closed'}")

        ledger = load_ledger()
        reconcile(api, ledger)
        if not dry:
            save_ledger(ledger)

        exits = 0
        if clock["is_open"] and not dry:
            exits += place_exits(api, ledger, today, overdue_only=True, dry=False)
            save_ledger(ledger)

        picks = []
        try:
            preds, _ = scan_for_entries(today, cal, args.days_ahead)
            if not preds.empty:
                picks, skipped = pick_entries(preds, ledger, set(api.positions().keys()), today, api)
                for sym, why in skipped:
                    print(f"  [SKIP] {sym}: {why}")
        except Exception:
            print("[SCAN] FAILED (exits will still go out):")
            traceback.print_exc()

        if dry:
            print("\n[DRY] Exits due:")
            exits = place_exits(api, ledger, today, overdue_only=False, dry=True)
            print("[DRY] Entries:")
            n = place_entries(api, ledger, picks, today, dry=True)
            print(f"\n[DRY] {exits} sell(s), {n} buy(s) would go out. Nothing was sent.")
            return

        clock = api.clock() if args.now else wait_for_trade_window(api, today)
        if not clock["is_open"]:
            print("[CLOSED] Market isn't open, no orders sent. Due exits go out next session.")
            save_ledger(ledger)
            return

        print("\n[EXITS]")
        exits += place_exits(api, ledger, today, overdue_only=False, dry=False)
        save_ledger(ledger)
        if exits:
            time.sleep(4)
            reconcile(api, ledger)
            save_ledger(ledger)

        print("[ENTRIES]")
        entries = 0
        left = minutes_to_close(api.clock())
        if not picks:
            print("  none today")
        elif left < MIN_MINUTES_LEFT:
            print(f"  [SKIP] only {left:.1f} min to the close, too late for new buys")
        else:
            entries = place_entries(api, ledger, picks, today, dry=False)
        save_ledger(ledger)
        if entries:
            time.sleep(4)
            reconcile(api, ledger)
            save_ledger(ledger)

        acct = api.account()
        n_open = sum(1 for t in ledger if t["status"] in ACTIVE)
        print(f"\n[SUMMARY] sells {exits} | buys {entries} | bot positions {n_open} | "
              f"equity {money(acct.get('equity'))}")


def cmd_status(args):
    api = Alpaca()
    print_account(api.account())
    positions = api.positions()
    ledger = load_ledger()
    reconcile(api, ledger)
    save_ledger(ledger)

    active = [t for t in ledger if t["status"] in ACTIVE]
    print(f"\nBOT POSITIONS ({len(active)})")
    if not active:
        print("  none")
    for t in active:
        pos = positions.get(t["alpaca_symbol"], {})
        upl = pos.get("unrealized_plpc")
        upl = f"{float(upl) * 100:+.2f}%" if upl not in (None, "") else "  -  "
        print(f"  {t['symbol']:6s} {t['status']:15s} earn {t['earnings_date']} {t['timing']:7s} "
              f"prob {t['prob']:.3f}  in {t.get('entry_day')}  out {t['exit_day']}  {upl}")

    others = sorted(set(positions) - {t["alpaca_symbol"] for t in active})
    if others:
        print(f"\nOTHER POSITIONS (not managed by the bot): {', '.join(others)}")

    if os.path.exists(HISTORY_CSV):
        h = pd.read_csv(HISTORY_CSV)
        if len(h):
            print(f"\nCLOSED TRADES ({len(h)})")
            ret = pd.to_numeric(h["return_pct"], errors="coerce")
            alpha = pd.to_numeric(h["alpha_pct"], errors="coerce")
            print(f"  win rate (return > 0):     {(ret > 0).mean() * 100:.1f}%")
            if alpha.notna().any():
                print(f"  hit rate (beat SPY >= 2%):  {(alpha.dropna() >= 2).mean() * 100:.1f}%  "
                      f"(model's target)")
                print(f"  avg alpha vs SPY:          {alpha.mean():+.2f}%")
            print(f"  avg return:                {ret.mean():+.2f}%")
            print(f"  total P&L:                 {money(pd.to_numeric(h['pnl_usd'], errors='coerce').sum())}")
            cols = ["symbol", "earnings_date", "timing", "prob", "return_pct", "alpha_pct", "pnl_usd"]
            print("\n  last 10:")
            print(h[cols].tail(10).to_string(index=False))


def cmd_flatten(args):
    if not args.yes:
        if input("Cancel ALL orders and close ALL paper positions? type yes: ").strip().lower() != "yes":
            print("Cancelled.")
            return
    start_log("flatten")
    api = Alpaca()
    api.cancel_all()
    api.close_all()
    ledger = load_ledger()
    for t in ledger:
        if t["status"] in ACTIVE:
            t["status"] = "closed_external"
            t["note"] = (t.get("note", "") + " flattened").strip()
    save_ledger(ledger)
    print("[FLATTEN] All orders cancelled, close orders sent for every position.")


def cmd_test(args):
    ok = True
    print(f"[1] Trading endpoint: {TRADING_URL} (paper)")
    api = Alpaca()
    try:
        acct = api.account()
        print_account(acct)
        c = api.clock()
        today = pd.Timestamp(c["timestamp"]).date()
        cal = TradingCalendar(api, today)
        nxt = [d for d in cal.days if d >= today][:5]
        print(f"[2] Clock OK: market {'OPEN' if c['is_open'] else 'closed'}; next sessions "
              f"{', '.join(str(d) for d in nxt)}")
        a = api.asset("AAPL")
        print(f"[3] Asset lookup OK: AAPL tradable={a.get('tradable')} fractionable={a.get('fractionable')}")
        print(f"[4] SPY price (IEX): {api.latest_price('SPY')}")
    except Exception as e:
        ok = False
        print(f"[X] Alpaca check failed: {e}")
    try:
        script, model = locate_live_script(), locate_model()
        print(f"[5] earnings_live: {script}")
        print(f"[6] model:         {model}")
        mod = load_live_module(script)
        _, features, report = mod.load_model(model)
        print(f"[7] Model loads: {len(features)} features, threshold "
              f"{(report or {}).get('optimal_threshold', 0.5)}")
    except Exception as e:
        ok = False
        print(f"[X] Model check failed: {e}")
    print(f"\n[DATA] Ledger/logs folder: {DATA_DIR}")
    print("\nALL GOOD. Next: python alpaca_trader.py run --dry-run" if ok else "\nFix the [X] lines above.")


def cmd_install_schedule(args):
    try:
        hh, mm = (int(x) for x in args.time.split(":"))
        assert 0 <= hh < 24 and 0 <= mm < 60
    except Exception:
        raise SystemExit("--time must be HH:MM (24h), e.g. 11:30")
    script = os.path.abspath(__file__)
    if os.name != "nt":
        print("Not Windows. Add this to crontab -e (times are local):")
        print(f"{mm} {hh} * * 1-5 cd {BASE_DIR} && {sys.executable} {script} run")
        return
    exe = sys.executable
    pyw = os.path.join(os.path.dirname(exe), "pythonw.exe")
    if os.path.exists(pyw):
        exe = pyw   # no console window sitting open while it waits for the close
    q = lambda s: s.replace("'", "''")
    ps = (
        f"$a = New-ScheduledTaskAction -Execute '{q(exe)}' -Argument '\"{q(script)}\" run' "
        f"-WorkingDirectory '{q(BASE_DIR)}'\n"
        f"$t = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday "
        f"-At '{hh:02d}:{mm:02d}'\n"
        "$s = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries "
        "-StartWhenAvailable -WakeToRun -ExecutionTimeLimit (New-TimeSpan -Hours 8)\n"
        f"Register-ScheduledTask -TaskName '{TASK_NAME}' -Action $a -Trigger $t -Settings $s "
        f"-Description 'Earnings model -> Alpaca paper trades' -Force | Out-Null\n"
        "Write-Output 'OK'\n"
    )
    os.makedirs(DATA_DIR, exist_ok=True)
    ps_path = os.path.join(DATA_DIR, "install_task.ps1")
    with open(ps_path, "w", encoding="utf-8") as f:
        f.write(ps)
    r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", ps_path],
                       capture_output=True, text=True)
    if "OK" in r.stdout:
        print(f"[SCHEDULE] '{TASK_NAME}' runs Mon-Fri at {hh:02d}:{mm:02d} local time")
        print(f"           {exe} \"{script}\" run")
        print(f"           Logs: {LOG_DIR}")
        print("           PC must be on (it wakes from sleep if Windows allows wake timers).")
    else:
        print("[SCHEDULE] Failed:\n" + (r.stderr or r.stdout))


def cmd_remove_schedule(args):
    if os.name != "nt":
        print("Not Windows. Remove the line from crontab -e.")
        return
    r = subprocess.run(["schtasks", "/Delete", "/TN", TASK_NAME, "/F"], capture_output=True, text=True)
    print(r.stdout or r.stderr)


def main():
    ap = argparse.ArgumentParser(description="Earnings model -> Alpaca paper trades")
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("run", help="scan + trade")
    r.add_argument("--now", action="store_true", help="trade immediately (don't wait for the close window)")
    r.add_argument("--dry-run", action="store_true", help="no orders, no ledger changes")
    r.add_argument("--days-ahead", type=int, default=SCAN_DAYS_AHEAD)
    sub.add_parser("status", help="positions + hit rate")
    f = sub.add_parser("flatten", help="close everything in the paper account")
    f.add_argument("--yes", action="store_true")
    sub.add_parser("test", help="check setup, no orders")
    i = sub.add_parser("install-schedule", help="Windows scheduled task, weekdays")
    i.add_argument("--time", default="09:00", help="local time HH:MM (default 09:00)")
    sub.add_parser("remove-schedule")
    args = ap.parse_args()

    handlers = {"run": cmd_run, "status": cmd_status, "flatten": cmd_flatten, "test": cmd_test,
                "install-schedule": cmd_install_schedule, "remove-schedule": cmd_remove_schedule}
    if args.cmd not in handlers:
        ap.print_help()
        return
    try:
        handlers[args.cmd](args)
    except SystemExit:
        raise
    except Exception:
        print("\n[FATAL]")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
