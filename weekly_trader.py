"""
Weekly model -> Alpaca PAPER trader.

Schedule matches the training label in weekly_predictor_v2.get_weekly_label():
  buy  near the close of the week's first session (normally Monday)
  sell near the close of the last session on/before the NEXT Monday

  python weekly_trader.py test       check keys, model and data (sends nothing)
  python weekly_trader.py dry-run    score the market and show picks (sends nothing)
  python weekly_trader.py run        normal scheduled run; does nothing on idle days
  python weekly_trader.py run-now    sell what's due and buy this week's picks immediately
  python weekly_trader.py status     positions and results so far

Keys come from env vars WEEKLY_APCA_API_KEY_ID / WEEKLY_APCA_API_SECRET_KEY.
"""
import glob
import json
import lzma
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

import weekly_predictor_v2 as wp

# ── Settings ─────────────────────────────────────────────────────────────────
TOP_N = 10                 # stocks bought each week
INVEST_FRACTION = 0.95     # share of the account invested, split equally
MINUTES_BEFORE_CLOSE = 20  # when to trade
MIN_SCORED = 300           # refuse to buy if fewer stocks could be scored
MIN_FEATURE_COVERAGE = 0.60  # refuse to buy if the model is missing too many inputs

TRADING_URL = "https://paper-api.alpaca.markets"   # paper only, on purpose
DATA_URL = "https://data.alpaca.markets"
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.getenv("WEEKLY_DATA_DIR") or os.path.join(HERE, "weekly_data")
MODEL_PATH = os.getenv("WEEKLY_MODEL_PATH") or os.path.join(HERE, "weekly_model.pkl")
EP_PATH = os.getenv("EARNINGS_PREDICTOR_PATH") or os.path.join(HERE, "earnings_predictor.py")
LEDGER = os.path.join(DATA_DIR, "ledger.json")
DEAD = {"canceled", "expired", "rejected", "done_for_day"}


# ── Alpaca ───────────────────────────────────────────────────────────────────
class Alpaca:
    def __init__(self):
        key = os.getenv("WEEKLY_APCA_API_KEY_ID", "").strip()
        sec = os.getenv("WEEKLY_APCA_API_SECRET_KEY", "").strip()
        if not key or not sec:
            raise SystemExit("[X] Missing WEEKLY_APCA_API_KEY_ID / WEEKLY_APCA_API_SECRET_KEY")
        self.s = requests.Session()
        self.s.headers.update({"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec})

    def _get(self, path, base=TRADING_URL, **params):
        for attempt in range(4):
            try:
                r = self.s.get(base + path, params=params, timeout=20)
                if r.status_code != 429 and r.status_code < 500:
                    break
            except requests.RequestException:
                if attempt == 3:
                    raise
            time.sleep(2 * (attempt + 1))
        if r.status_code == 404:
            return None
        if r.status_code in (401, 403):
            raise SystemExit("[X] Alpaca rejected the keys. Use the PAPER keys of the weekly account.")
        r.raise_for_status()
        return r.json()

    def account(self):
        return self._get("/v2/account")

    def clock(self):
        return self._get("/v2/clock")

    def sessions(self, start, end):
        return [date.fromisoformat(d["date"]) for d in
                self._get("/v2/calendar", start=str(start), end=str(end))]

    def positions(self):
        return {p["symbol"]: p for p in self._get("/v2/positions")}

    def asset(self, sym):
        return self._get(f"/v2/assets/{sym}")

    def price(self, sym):
        d = self._get(f"/v2/stocks/{sym}/trades/latest", base=DATA_URL, feed="iex")
        return float(d["trade"]["p"]) if d else None

    def order(self, oid):
        return self._get(f"/v2/orders/{oid}")

    def submit(self, body):
        """Not retried blindly: client_order_id makes a repeat harmless."""
        def existing():
            return self._get("/v2/orders:by_client_order_id",
                             client_order_id=body["client_order_id"])
        try:
            r = self.s.post(TRADING_URL + "/v2/orders", json=body, timeout=20)
        except requests.RequestException:
            time.sleep(3)
            o = existing()
            if o:
                return o
            raise
        if r.status_code in (200, 201):
            return r.json()
        o = existing()
        if o:
            return o
        raise RuntimeError(f"{r.status_code} {r.text[:200]}")


# ── Ledger ───────────────────────────────────────────────────────────────────
def load_ledger():
    if os.path.exists(LEDGER):
        with open(LEDGER) as f:
            return json.load(f)
    return []


def save_ledger(ledger):
    os.makedirs(DATA_DIR, exist_ok=True)
    tmp = LEDGER + ".tmp"
    with open(tmp, "w") as f:
        json.dump(ledger, f, indent=1)
    os.replace(tmp, LEDGER)
    closed = [t for t in ledger if t["status"] == "closed"]
    if closed:
        pd.DataFrame(closed).to_csv(os.path.join(DATA_DIR, "trade_history.csv"), index=False)


def sync(api, ledger):
    """Update the ledger from what actually filled at Alpaca."""
    for t in ledger:
        if t["status"] not in ("buying", "selling"):
            continue
        side = "entry" if t["status"] == "buying" else "exit"
        o = api.order(t[f"{side}_order"])
        if not o:
            continue
        filled = float(o.get("filled_qty") or 0)
        done = o["status"] == "filled"
        dead = o["status"] in DEAD
        if side == "entry":
            if done or (dead and filled > 0):
                t.update(status="open", qty=filled, entry_price=float(o["filled_avg_price"]))
            elif dead:
                t["status"] = "not_filled"
        elif done or dead:
            if filled > 0:
                t["sold_qty"] = t.get("sold_qty", 0) + filled
                t["proceeds"] = t.get("proceeds", 0) + filled * float(o["filled_avg_price"])
            if done:
                t["exit_price"] = t["proceeds"] / t["sold_qty"]
                t["return_pct"] = round((t["exit_price"] / t["entry_price"] - 1) * 100, 3)
                if t.get("spy_entry") and t.get("spy_exit"):
                    spy = (t["spy_exit"] / t["spy_entry"] - 1) * 100
                    t["vs_spy_pct"] = round(t["return_pct"] - spy, 3)
                t["status"] = "closed"
            else:
                t["status"] = "open"      # retry on the next run, as a new order
                t["sell_tries"] = t.get("sell_tries", 0) + 1
    save_ledger(ledger)


def wait_fills(api, ledger, seconds=180):
    end = time.time() + seconds
    while True:
        sync(api, ledger)
        if not any(t["status"] in ("buying", "selling") for t in ledger) or time.time() > end:
            return
        time.sleep(5)


# ── Scoring ──────────────────────────────────────────────────────────────────
def monday_of(d):
    return d - timedelta(days=d.weekday())


def download_prices(symbols):
    out = {}
    for i in range(0, len(symbols), 100):
        chunk = symbols[i:i + 100]
        for attempt in range(3):
            todo = [s for s in chunk if s not in out]
            if not todo:
                break
            try:
                raw = wp.yf.download(todo, period="2y", auto_adjust=True, group_by="ticker",
                                     progress=False, threads=4)
                for s in todo:
                    if s in raw.columns.get_level_values(0):
                        df = raw[s].dropna(subset=["Close"])
                        if len(df) >= 60:
                            df.index = pd.to_datetime(df.index).tz_localize(None)
                            out[s] = df
            except Exception as e:
                print(f"  [WARN] price batch failed: {e}")
            if len([s for s in chunk if s not in out]) < 5:
                break
            time.sleep(5 * (attempt + 1))
        print(f"  prices: {len(out)}/{min(i + 100, len(symbols))}", flush=True)
    return out


def load_universe():
    """The exact stocks (and sectors) the model was trained on. A fixed list, because
    the live S&P 400 lookup fails or returns different stocks depending on the machine."""
    with open(os.path.join(HERE, "universe.json")) as f:
        return json.load(f)


def raw_score(model, X):
    """Score before calibration. Calibration rounds many stocks to the same probability,
    so without this the top 10 would just be tied stocks in alphabetical order."""
    parts = getattr(model, "calibrated_classifiers_", None)
    if not parts:
        return model.predict_proba(X)[:, 1]
    return np.mean([c.estimator.predict_proba(X)[:, 1] for c in parts], axis=0)


def load_model():
    parts = sorted(glob.glob(MODEL_PATH + ".xz.part*"))
    if parts and not os.path.exists(MODEL_PATH):   # stored compressed, in pieces
        data = b"".join(open(p, "rb").read() for p in parts)
        with open(MODEL_PATH, "wb") as f:
            f.write(lzma.decompress(data))
    if not os.path.exists(MODEL_PATH):
        raise SystemExit(f"[X] {MODEL_PATH} not found. Put weekly_model.pkl next to this script.")
    model, features, report = wp.load_model_file(MODEL_PATH)
    v = report.get("feature_schema_version")
    if v != wp.FEATURE_SCHEMA_VERSION and v != "weekly-v2-insider-edgar-proximity":  # v3 only adds ix2_ inputs
        print(f"[WARN] Model was trained with feature version {v}, script is {wp.FEATURE_SCHEMA_VERSION}")
    return model, features, report


def score_market(monday, limit=None):
    """Same feature code as training. Missing inputs stay blank so the model's own
    imputer fills them with training medians (predict_this_week() used 0 instead)."""
    model, features, report = load_model()
    if os.path.exists(EP_PATH):
        wp._load_ep_module(EP_PATH)
    sectors = load_universe()
    symbols = sorted(sectors)
    if limit:
        symbols = symbols[:limit]
    prices = download_prices(sorted(set(symbols) | {"SPY"}))
    if "SPY" not in prices:
        raise RuntimeError("no SPY prices")
    spy = prices["SPY"]
    names = [s for s in symbols if s in prices and s != "SPY"]
    mon = pd.Timestamp(monday)

    # A stale feed would silently score last week's data again.
    newest = spy.index[spy.index < mon].max()
    if (mon - newest).days > 5:
        raise RuntimeError(f"price data is stale (latest {newest.date()})")

    text = " ".join(features)
    earnings = {}
    if any(k in text for k in ("trading_days_to_earnings", "reports_", "earnings_has_data")):
        print("  fetching earnings dates...", flush=True)
        with ThreadPoolExecutor(4) as ex:
            earnings = dict(zip(names, ex.map(
                lambda s: wp.get_upcoming_earnings_dates(wp.yf.Ticker(s)), names)))
    rows = []
    for s in names:
        facts = None
        if wp._EP is not None:
            try:
                facts = wp._EP._fetch_edgar_facts(s)
            except Exception:
                pass
        f = wp.build_weekly_feature_vector(s, mon, prices[s], spy, facts, earnings.get(s))
        if f:
            f["sector"] = sectors.get(s, "Unknown")
            rows.append(f)
    if not rows:
        raise RuntimeError("no stocks scored")
    df = pd.DataFrame(rows)
    df = pd.concat([df, wp.apply_sector_z(df, report.get("sector_stats", {}), wp.SECTOR_Z_COLS)], axis=1)
    codes = {c: i for i, c in enumerate(report.get("sector_categories", []))}
    df["sector_code"] = df["sector"].map(codes).astype(float)
    X = df.reindex(columns=features).apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    df["prob"] = model.predict_proba(X)[:, 1]
    df["raw"] = raw_score(model, X)

    missing = [f for f in features if X[f].notna().mean() < 0.05]
    coverage = 1 - len(missing) / len(features)
    print(f"[SCORE] {len(df)} stocks | {len(features) - len(missing)}/{len(features)} model inputs available")
    if missing:
        print(f"  not available (using training averages): {', '.join(missing)}")
    print(f"  {(df['prob'] == df['prob'].max()).sum()} stocks tie for the top score; raw score breaks the tie")
    top = (df.sort_values(["prob", "raw", "symbol"], ascending=[False, False, True])
             [["symbol", "prob", "raw", "sector", "rsi", "rel_1m", "vol_21d"]].reset_index(drop=True))
    return top, len(df), coverage


def picks_for(monday, limit=None):
    top, n, coverage = score_market(monday, limit)
    print(top.head(TOP_N).round(3).to_string(index=False))
    if not limit:
        if n < MIN_SCORED:
            raise RuntimeError(f"only {n} stocks scored (need {MIN_SCORED})")
        if coverage < MIN_FEATURE_COVERAGE:
            raise RuntimeError(f"only {coverage:.0%} of model inputs available")
    os.makedirs(DATA_DIR, exist_ok=True)
    top.head(50).to_csv(os.path.join(DATA_DIR, f"picks_{monday}.csv"), index=False)
    return top


# ── Trading ──────────────────────────────────────────────────────────────────
def week_plan(api, today):
    """(monday, entry day or None, exit day), as in get_weekly_label()."""
    monday = monday_of(today)
    days = api.sessions(monday, monday + timedelta(days=7))
    entry = next((d for d in days if d < monday + timedelta(days=5)), None)
    return monday, entry, max(days) if days else None


def sell_due(api, ledger, today):
    due = [t for t in ledger if t["status"] == "open" and t["exit_day"] <= str(today)]
    if not due:
        return
    held, spy = api.positions(), api.price("SPY")
    for t in due:
        left = round(t["qty"] - t.get("sold_qty", 0), 9)
        pos = held.get(t["alpaca"])
        if not pos:
            t["status"] = "closed_elsewhere"
            continue
        qty = min(left, float(pos["qty"]))
        try:
            o = api.submit({"symbol": t["alpaca"], "qty": f"{qty:.9f}".rstrip("0").rstrip("."),
                            "side": "sell", "type": "market", "time_in_force": "day",
                            "client_order_id": f"weekly-{t['week']}-{t['alpaca']}-sell-{t.get('sell_tries', 0)}"})
            t.update(status="selling", exit_order=o["id"], sold_on=str(today), spy_exit=spy)
            print(f"  SELL {t['symbol']} {qty}")
        except Exception as e:
            print(f"  [WARN] sell {t['symbol']} failed: {e}")
        save_ledger(ledger)
    wait_fills(api, ledger)


def buy_week(api, ledger, top, monday, exit_day, today):
    acct = api.account()
    if acct.get("trading_blocked") or acct.get("account_blocked"):
        raise RuntimeError("Alpaca account is blocked from trading")
    dollars = round(float(acct["equity"]) * INVEST_FRACTION / TOP_N, 2)
    spy = api.price("SPY")
    have = {t["symbol"] for t in ledger if t["week"] == str(monday)
            and t["status"] != "not_filled"}
    for _, r in top.iterrows():
        if len(have) >= TOP_N:
            break
        sym = r["symbol"]
        if sym in have:
            continue
        alp = sym.replace("-", ".")
        try:
            a = api.asset(alp)
            if not a or not a.get("tradable"):
                print(f"  skip {sym}: not tradable on Alpaca")
                continue
            body = {"symbol": alp, "side": "buy", "type": "market", "time_in_force": "day",
                    "client_order_id": f"weekly-{monday}-{alp}-buy"}
            if a.get("fractionable"):
                body["notional"] = str(dollars)
            else:
                qty = int(dollars // api.price(alp))
                if qty < 1:
                    continue
                body["qty"] = str(qty)
            o = api.submit(body)
        except Exception as e:
            print(f"  [WARN] buy {sym} failed: {e}")
            continue
        ledger.append({"week": str(monday), "symbol": sym, "alpaca": alp, "status": "buying",
                       "prob": round(float(r["prob"]), 4), "bought_on": str(today),
                       "exit_day": str(exit_day), "entry_order": o["id"], "spy_entry": spy})
        have.add(sym)
        save_ledger(ledger)
        print(f"  BUY {sym} ${dollars:,.0f} (score {r['prob']:.3f})")
    wait_fills(api, ledger)
    if len(have) < TOP_N:
        raise RuntimeError(f"only {len(have)} of {TOP_N} buys went through")


def wait_for_close(api):
    """Sleep until MINUTES_BEFORE_CLOSE. False if today's session is already over."""
    while True:
        c = api.clock()
        now, close = pd.Timestamp(c["timestamp"]), pd.Timestamp(c["next_close"])
        if close.date() != now.tz_convert(close.tz).date():
            return False
        left = (close - now).total_seconds() - MINUTES_BEFORE_CLOSE * 60
        if left <= 0:
            return bool(c["is_open"])
        print(f"[WAIT] trading in {left / 60:.0f} min", flush=True)
        time.sleep(min(left + 1, 1800))


def cmd_run(now=False):
    api, ledger = Alpaca(), load_ledger()
    sync(api, ledger)
    today = pd.Timestamp(api.clock()["timestamp"]).date()
    monday, entry, exit_day = week_plan(api, today)
    due = any(t["status"] == "open" and t["exit_day"] <= str(today) for t in ledger)
    week_buys = sum(t["week"] == str(monday) and t["status"] != "not_filled" for t in ledger)
    want_buy = week_buys < TOP_N and (now or today == entry)
    if today not in api.sessions(today, today):
        print("[IDLE] Market closed today.")
        return
    if not due and not want_buy:
        print(f"[IDLE] Nothing to do today. This week's buy day: {entry}, sell day: {exit_day}.")
        return
    problem = top = None
    if want_buy:
        try:
            top = picks_for(monday)
        except (Exception, SystemExit) as e:
            problem = f"not buying: {e}"      # due sells still go ahead
            print(f"[X] {problem}")
    if now:
        if not api.clock()["is_open"]:
            raise SystemExit("[X] Market is closed; run-now only works while it's open.")
    elif not wait_for_close(api):
        raise SystemExit("[X] Started after the close, so today's trades were missed.")
    sell_due(api, ledger, today)
    if top is not None:
        buy_week(api, ledger, top, monday, exit_day, today)
    cmd_status(api)
    if problem:
        raise SystemExit(f"[X] {problem}")   # makes GitHub email you


def cmd_status(api=None):
    api = api or Alpaca()
    ledger = load_ledger()
    sync(api, ledger)
    a = api.account()
    print(f"\n[ACCOUNT] equity ${float(a['equity']):,.2f}  cash ${float(a['cash']):,.2f}")
    for t in ledger:
        if t["status"] in ("open", "buying", "selling"):
            print(f"  {t['status']:8s}{t['symbol']:6s} sell on {t['exit_day']}")
    done = [t for t in ledger if t["status"] == "closed" and "vs_spy_pct" in t]
    if done:
        x = np.array([t["vs_spy_pct"] for t in done])
        print(f"[RESULTS] {len(x)} closed | avg vs SPY {x.mean():+.2f}% | beat SPY by "
              f"{wp.BEAT_THRESHOLD:.1%}+: {(x >= wp.BEAT_THRESHOLD * 100).mean():.0%}")


def cmd_test():
    api = Alpaca()
    a = api.account()
    print(f"[1] Keys OK (paper). Equity ${float(a['equity']):,.2f}")
    today = pd.Timestamp(api.clock()["timestamp"]).date()
    mon, entry, exit_day = week_plan(api, today)
    print(f"[2] Calendar OK. This week: buy {entry}, sell {exit_day}")
    print(f"[3] SPY price {api.price('SPY')}")
    picks_for(mon, limit=25)
    print("[4] Model and price data OK (25-stock sample)\nALL GOOD")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "test"
    if mode == "dry-run":
        picks_for(monday_of(pd.Timestamp.now(tz="America/New_York").date()))
        print("[DRY RUN] Nothing was sent.")
    elif mode in ("run", "run-now"):
        cmd_run(now=mode == "run-now")
    elif mode == "status":
        cmd_status()
    elif mode == "test":
        cmd_test()
    else:
        raise SystemExit(__doc__)
