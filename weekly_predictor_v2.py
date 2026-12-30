"""
╔══════════════════════════════════════════════════════════════════════════════╗
║           WEEKLY STOCK OUTPERFORMANCE PREDICTOR  v2                         ║
║                                                                             ║
║  Run every Monday morning to get the Top 10 S&P 1000 stocks most likely    ║
║  to beat SPY by ≥1.5% over the coming Mon-Fri week.                        ║
║                                                                             ║
║  v2 changes vs v1 — everything learned building/hardening the earnings     ║
║  predictor over the last two weeks, ported here:                            ║
║    • Checkpointing during collection (schema-versioned, safe resume,        ║
║      no auto-delete) — a multi-hour run no longer loses everything on a    ║
║      crash.                                                                 ║
║    • Memory-safe chunk reload (per-chunk DataFrame + float32 downcast      ║
║      instead of one giant list of dicts) — the same pattern that fixed     ║
║      an OOM kill on the earnings predictor.                                 ║
║    • Per-stock timeout during both collection and live scoring — one       ║
║      hanging yfinance call no longer stalls the whole run silently.        ║
║    • Fixed a real bug: fetch_sector_map() read `.sector` off yfinance's    ║
║      fast_info object, which doesn't have a sector field at all — every    ║
║      stock was silently landing on "Unknown". Now uses the real `.info`.   ║
║    • Fixed a real lookahead leak: sector z-score mean/std used to be       ║
║      computed across the WHOLE dataset (future weeks included) before the  ║
║      walk-forward split even happened. Now computed from the training      ║
║      split only, exactly like feature selection already correctly was.     ║
║    • Removed a dead S&P 400 source URL (repo doesn't exist).               ║
║    • Added a NaN-coverage report with threshold-based feature dropping,    ║
║      instead of blindly fillna(0)-ing everything before feature selection. ║
║    • New point-in-time features, reused directly from the already-tested  ║
║      earnings_predictor.py rather than re-implemented from scratch:        ║
║        - Insider trading (EDGAR bulk Form 4) — genuinely point-in-time.    ║
║        - EDGAR fundamentals (revenue growth, margin trend) — genuinely     ║
║          point-in-time (fetched once per stock, computed per week).        ║
║        - Earnings proximity ("days until next earnings report") — real    ║
║          historical dates, with an honest caveat: this assumes the exact  ║
║          date was knowable further in advance than companies typically    ║
║          confirm it, so treat it as a soft approximation, not a hard      ║
║          point-in-time guarantee like the other two.                       ║
║    • Training and live-scoring now build features through the SAME        ║
║      function, so there's no way for the two to silently drift apart.     ║
║                                                                             ║
║  Evaluation method: walk-forward weekly hit rate over the most recent      ║
║  15% of training weeks — simulates real Monday-morning usage rather than   ║
║  cherry-picking the model's most confident historical calls.                ║
╚══════════════════════════════════════════════════════════════════════════════╝

INSTALL:
    pip install yfinance scikit-learn pandas numpy matplotlib requests textblob lxml

USAGE:
    python weekly_predictor.py                        # interactive
    python weekly_predictor.py --non-interactive       # no prompts, use defaults
    python weekly_predictor.py --load-model y          # skip retraining

    Insider/EDGAR features need earnings_predictor.py on disk (any recent
    version — functions are reused via dynamic import, not duplicated):
    python weekly_predictor.py --earnings-predictor-path "earnings_predictor (29).py"
"""

import os
import sys
import time
import warnings
import pickle
import json
import glob
import importlib.util
import requests

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
MODEL_FILE          = os.path.join(os.getcwd(), "weekly_model.pkl")
MIN_HISTORY_YEARS   = 5       # years of weekly data to train on
TOP_N                = 10      # stocks to output each Monday
BEAT_THRESHOLD       = 0.015   # stock must beat SPY by this much (1.5%)
WALKFORWARD_PCT      = 0.15    # most recent 15% of weeks used for walk-forward eval

# Bumped whenever the feature-computation pipeline changes in a way that would
# make old checkpoint chunks incompatible with a fresh run (new/renamed
# feature keys, changed point-in-time logic). Prevents silently resuming
# training on stale, pre-fix chunks the same way the earnings predictor's
# checkpoints are now protected.
FEATURE_SCHEMA_VERSION = "weekly-v3-interactions"

CHECKPOINT_EVERY     = 100     # stocks between checkpoint saves during collection
STOCK_TIMEOUT_SEC    = 45      # per-stock timeout during collection / scoring

# Coverage bar for keeping a feature at all. Deliberately more forgiving than
# the 90% bar the earnings predictor settled on — that threshold was tuned
# for a much sparser, more heterogeneous feature set (thousands of pairwise
# interactions built on inconsistently-available fundamentals). This script's
# base feature set is smaller and mostly technical, which is naturally much
# better covered — a 90% bar here would be needlessly strict. Tune via
# --nan-threshold if your own data's coverage looks different.
NAN_COVERAGE_THRESHOLD = 0.40   # keep columns with < this fraction NaN
# ─────────────────────────────────────────────────────────────────────────────

import yfinance as yf

try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except ImportError:
    TEXTBLOB_AVAILABLE = False

try:
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.feature_selection import mutual_info_classif, RFE
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.metrics import roc_auc_score, average_precision_score
    SKLEARN_AVAILABLE = True
except ImportError:
    print("scikit-learn not found. Run: pip install scikit-learn")
    sys.exit(1)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 0 – OPTIONAL REUSE OF earnings_predictor.py'S DATA FUNCTIONS
# Insider trading (bulk EDGAR Form 4), EDGAR fundamentals, and historical
# earnings dates are all already built, tested, and point-in-time-hardened
# there — reused directly via dynamic import instead of re-implemented and
# risking the two copies drifting apart.
# ══════════════════════════════════════════════════════════════════════════════
_EP = None   # the imported earnings_predictor module, if available


def _load_ep_module(path: Optional[str]):
    global _EP
    if not path:
        print("[DATA] No --earnings-predictor-path given — insider/EDGAR/earnings-"
              "proximity features will be skipped (technical + sector features only).")
        return None
    if not os.path.exists(path):
        print(f"[DATA] {path} not found — insider/EDGAR/earnings-proximity features skipped.")
        return None
    try:
        spec = importlib.util.spec_from_file_location("ep", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod._load_cik_map()
        mod._load_insider_db()
        print(f"[DATA] Loaded {path} — insider/EDGAR/earnings-proximity features enabled")
        _EP = mod
        return mod
    except Exception as e:
        print(f"[DATA] Failed to load {path}: {e} — those features will be skipped.")
        return None


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 – UNIVERSE
# ══════════════════════════════════════════════════════════════════════════════

def get_sp1000_symbols() -> List[str]:
    """Fetch S&P 500 + S&P 400 mid-cap symbols (= S&P 1000)."""
    symbols = set()

    # S&P 500
    try:
        url = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/master/data/constituents.csv"
        df  = pd.read_csv(url)
        symbols.update(df["Symbol"].tolist())
        print(f"[DATA] Loaded {len(symbols)} S&P 500 symbols")
    except Exception as e:
        print(f"[DATA] S&P 500 fetch failed: {e}")

    # S&P 400 mid-cap — try multiple sources
    sp400_fetched = False

    # Source 1: Wikipedia with proper headers to avoid 403
    try:
        import lxml  # noqa: F401
        resp = requests.get(
            "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                                   "AppleWebKit/537.36 (KHTML, like Gecko) "
                                   "Chrome/120.0.0.0 Safari/537.36"},
            timeout=10
        )
        tables = pd.read_html(resp.text)
        for t in tables:
            for col in ["Symbol", "Ticker", "Ticker symbol"]:
                if col in t.columns:
                    symbols.update(t[col].dropna().tolist())
                    sp400_fetched = True
                    break
            if sp400_fetched:
                break
    except Exception:
        pass

    # Source 2: Nasdaq screener for mid-caps as fallback
    if not sp400_fetched:
        try:
            url = ("https://api.nasdaq.com/api/screener/stocks"
                   "?tableonly=true&limit=500&exchange=NYSE&marketcap=mid")
            headers = {"User-Agent": "Mozilla/5.0"}
            resp = requests.get(url, headers=headers, timeout=10)
            data = resp.json()
            rows = data.get("data", {}).get("table", {}).get("rows", [])
            for row in rows:
                sym = row.get("symbol", "")
                if sym:
                    symbols.add(sym)
            sp400_fetched = True
        except Exception:
            pass

    if sp400_fetched:
        print(f"[DATA] Combined universe: {len(symbols)} symbols (S&P 500 + mid-caps)")
    else:
        print("[DATA] Could not fetch S&P 400 — using S&P 500 only")

    symbols = [s.replace(".", "-") for s in symbols
               if isinstance(s, str) and len(s) <= 5]
    return sorted(set(symbols))


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 – FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════

def compute_weekly_features(
    symbol: str,
    price_df: pd.DataFrame,
    spy_df: pd.DataFrame,
    monday: pd.Timestamp,
) -> Optional[Dict]:
    """
    Build the TECHNICAL portion of a stock's feature vector as of a Monday
    morning. All features use only data strictly before that Monday.
    Insider/EDGAR/earnings-proximity features are added separately by
    build_weekly_feature_vector() below, so this stays a clean, reusable
    technical-only building block.
    """
    try:
        hist = price_df[price_df.index < monday].copy()
        spy  = spy_df[spy_df.index < monday].copy()

        if len(hist) < 60 or len(spy) < 60:
            return None

        close  = hist["Close"]
        volume = hist["Volume"]

        # ── Returns ────────────────────────────────────────────────────────────
        ret_1w  = close.pct_change(5).iloc[-1]
        ret_2w  = close.pct_change(10).iloc[-1]
        ret_1m  = close.pct_change(21).iloc[-1]
        ret_3m  = close.pct_change(63).iloc[-1]
        ret_6m  = close.pct_change(126).iloc[-1]
        ret_1y  = close.pct_change(252).iloc[-1]

        # ── SPY-relative momentum ──────────────────────────────────────────────
        spy_ret_1w = spy["Close"].pct_change(5).iloc[-1]
        spy_ret_1m = spy["Close"].pct_change(21).iloc[-1]
        spy_ret_3m = spy["Close"].pct_change(63).iloc[-1]
        rel_1w     = ret_1w  - spy_ret_1w
        rel_1m     = ret_1m  - spy_ret_1m
        rel_3m     = ret_3m  - spy_ret_3m

        # ── Volatility ─────────────────────────────────────────────────────────
        daily_rets = close.pct_change().dropna()
        vol_5d  = daily_rets.iloc[-5:].std()  * np.sqrt(252)
        vol_21d = daily_rets.iloc[-21:].std() * np.sqrt(252)
        vol_63d = daily_rets.iloc[-63:].std() * np.sqrt(252)
        vol_ratio = vol_5d / vol_21d if vol_21d > 0 else 1.0
        if "High" in hist.columns and "Low" in hist.columns:
            atr = (hist["High"] - hist["Low"]).iloc[-14:].mean()
            atr_pct = atr / close.iloc[-1] if close.iloc[-1] > 0 else np.nan
        else:
            atr_pct = np.nan

        # ── Moving averages ────────────────────────────────────────────────────
        price  = close.iloc[-1]
        ma5    = close.iloc[-5:].mean()
        ma20   = close.iloc[-20:].mean()
        ma50   = close.iloc[-50:].mean()
        ma200  = close.iloc[-200:].mean() if len(close) >= 200 else np.nan

        price_to_ma5   = price / ma5   if ma5   > 0 else np.nan
        price_to_ma20  = price / ma20  if ma20  > 0 else np.nan
        price_to_ma50  = price / ma50  if ma50  > 0 else np.nan
        price_to_ma200 = price / ma200 if (ma200 and ma200 > 0) else np.nan

        ma5_above_ma20  = int(ma5  > ma20)  if (ma5  > 0 and ma20  > 0) else 0
        ma20_above_ma50 = int(ma20 > ma50)  if (ma20 > 0 and ma50  > 0) else 0
        ma50_above_ma200 = int(ma50 > ma200) if (ma50 > 0 and ma200 and ma200 > 0) else 0

        high_52w = close.iloc[-252:].max() if len(close) >= 252 else close.max()
        low_52w  = close.iloc[-252:].min() if len(close) >= 252 else close.min()
        range_52w = high_52w - low_52w
        price_in_52w = (price - low_52w) / range_52w if range_52w > 0 else 0.5

        # ── RSI ────────────────────────────────────────────────────────────────
        delta = close.diff()
        gain  = delta.where(delta > 0, 0).rolling(14).mean()
        loss  = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs    = gain / loss.replace(0, np.nan)
        rsi   = (100 - 100 / (1 + rs)).iloc[-1]

        # ── MACD ───────────────────────────────────────────────────────────────
        ema12      = close.ewm(span=12, adjust=False).mean()
        ema26      = close.ewm(span=26, adjust=False).mean()
        macd       = ema12 - ema26
        macd_sig   = macd.ewm(span=9, adjust=False).mean()
        macd_hist  = (macd - macd_sig).iloc[-1]
        macd_cross = int((macd.iloc[-1] > macd_sig.iloc[-1]) and
                         (macd.iloc[-2] <= macd_sig.iloc[-2]))

        # ── Volume ─────────────────────────────────────────────────────────────
        vol_ratio_5_20 = (volume.iloc[-5:].mean() /
                          volume.iloc[-20:].mean()) if volume.iloc[-20:].mean() > 0 else 1.0
        vol_trend = (volume.iloc[-5:].mean() /
                     volume.iloc[-10:-5].mean()) if volume.iloc[-10:-5].mean() > 0 else 1.0

        # ── Calendar / seasonality ─────────────────────────────────────────────
        month      = monday.month
        week_of_yr = monday.isocalendar()[1]
        month_sin  = np.sin(2 * np.pi * month / 12)
        month_cos  = np.cos(2 * np.pi * month / 12)
        week_sin   = np.sin(2 * np.pi * week_of_yr / 52)

        # ── Mean reversion signal ──────────────────────────────────────────────
        roll_mean = close.iloc[-20:].mean()
        roll_std  = close.iloc[-20:].std()
        zscore_20d = (price - roll_mean) / roll_std if roll_std > 0 else 0.0

        # ── Consecutive up/down weeks ──────────────────────────────────────────
        weekly_rets = close.resample("W").last().pct_change().dropna()
        if len(weekly_rets) >= 3:
            consec_up   = int(all(weekly_rets.iloc[-3:] > 0))
            consec_down = int(all(weekly_rets.iloc[-3:] < 0))
            last_week_ret = weekly_rets.iloc[-1]
        else:
            consec_up = consec_down = 0
            last_week_ret = np.nan

        return {
            "symbol": symbol, "monday": str(monday.date()),
            "ret_1w": ret_1w, "ret_2w": ret_2w, "ret_1m": ret_1m,
            "ret_3m": ret_3m, "ret_6m": ret_6m, "ret_1y": ret_1y,
            "rel_1w": rel_1w, "rel_1m": rel_1m, "rel_3m": rel_3m,
            "vol_5d": vol_5d, "vol_21d": vol_21d, "vol_63d": vol_63d,
            "vol_ratio": vol_ratio, "atr_pct": atr_pct,
            "price_to_ma5": price_to_ma5, "price_to_ma20": price_to_ma20,
            "price_to_ma50": price_to_ma50, "price_to_ma200": price_to_ma200,
            "ma5_above_ma20": ma5_above_ma20, "ma20_above_ma50": ma20_above_ma50,
            "ma50_above_ma200": ma50_above_ma200, "price_in_52w": price_in_52w,
            "rsi": rsi, "macd_hist": macd_hist, "macd_cross": macd_cross,
            "vol_ratio_5_20": vol_ratio_5_20, "vol_trend": vol_trend,
            "month_sin": month_sin, "month_cos": month_cos, "week_sin": week_sin,
            "zscore_20d": zscore_20d,
            "consec_up": consec_up, "consec_down": consec_down,
            "last_week_ret": last_week_ret,
        }
    except Exception:
        return None


def get_earnings_proximity_features(monday: pd.Timestamp, earnings_dates: Optional[List]) -> Dict:
    """
    Trading-days-to-next-earnings / reports-this-week features from real
    historical earnings dates.

    HONEST CAVEAT: this uses the actual date a company reported, which is
    real historical fact — but a real live system on a past Monday would
    often only know the earnings date was "sometime this quarter," not the
    exact day, until the company confirmed it (typically 1-4 weeks ahead).
    So this is a softer approximation than the insider/EDGAR features below
    — it doesn't leak the earnings OUTCOME, but it does assume slightly
    more advance date-certainty than was realistically available every
    single week. Treat it as a useful signal, not a guaranteed-clean one.
    """
    feats = {"trading_days_to_earnings": np.nan, "reports_this_week": 0,
             "reports_next_week": 0, "earnings_has_data": 0}
    if not earnings_dates:
        return feats
    try:
        future = [d for d in earnings_dates if d >= monday]
        if not future:
            return feats
        feats["earnings_has_data"] = 1
        next_date = min(future)
        feats["trading_days_to_earnings"] = float((next_date - monday).days)
        feats["reports_this_week"] = int(monday <= next_date <= monday + timedelta(days=4))
        feats["reports_next_week"] = int(monday + timedelta(days=7) <= next_date <= monday + timedelta(days=11))
    except Exception:
        pass
    return feats


def get_upcoming_earnings_dates(ticker) -> Optional[List]:
    """LIVE-SCORING ONLY. _fetch_earnings_dates_yf() (reused from
    earnings_predictor.py) is deliberately filtered to dates strictly
    before 'today' — correct for historical training, but that means it
    always excludes the one thing live scoring actually needs: the
    upcoming earnings date. ticker.calendar exposes that instead."""
    try:
        cal = ticker.calendar
        if isinstance(cal, dict) and "Earnings Date" in cal:
            dates = cal["Earnings Date"]
            if not isinstance(dates, list):
                dates = [dates]
            return [pd.Timestamp(d) for d in dates if d is not None]
    except Exception:
        pass
    return None


def generate_interaction_features(feats: Dict) -> Dict:
    """
    Pairwise (2-way) interaction features from numeric base features —
    ported directly from earnings_predictor.py's generate_interaction_features,
    same logic. With ~30-40 base features here (smaller than the earnings
    model's ~103), this produces roughly 400-700 candidates, not thousands —
    tractable without the earnings model's top-300 MI pre-filter step being
    strictly necessary, though select_features() still applies one for speed
    given this dataset's much larger row count.
    """
    numeric_feats = {}
    for k, v in feats.items():
        if k in ("symbol", "monday"):
            continue
        try:
            val = float(v)
            if not np.isnan(val) and not np.isinf(val):
                numeric_feats[k] = val
        except (TypeError, ValueError):
            continue

    keys = list(numeric_feats.keys())
    interactions = {}
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            k1, k2 = keys[i], keys[j]
            interactions[f"ix2_{k1}_x_{k2}"] = numeric_feats[k1] * numeric_feats[k2]
    return interactions


def build_weekly_feature_vector(
    symbol: str, monday: pd.Timestamp, price_df: pd.DataFrame, spy_df: pd.DataFrame,
    edgar_facts=None, earnings_dates: Optional[List] = None,
    include_insider: bool = True, include_edgar: bool = True, include_earnings_prox: bool = True,
    include_interactions: bool = True,
) -> Optional[Dict]:
    """
    The SINGLE feature-building function used by both training data
    collection and live weekly scoring — guarantees the two can never
    silently drift apart, which was a real risk in the original design
    (technical features were shared, but nothing else was factored out).
    """
    feats = compute_weekly_features(symbol, price_df, spy_df, monday)
    if feats is None:
        return None

    if include_insider and _EP is not None:
        try:
            feats.update(_EP.get_yf_insider_features(symbol, monday))
        except Exception:
            pass

    if include_edgar and _EP is not None:
        try:
            feats.update(_EP.get_edgar_fundamentals_from_facts(edgar_facts, monday))
        except Exception:
            pass

    if include_earnings_prox:
        feats.update(get_earnings_proximity_features(monday, earnings_dates))

    if include_interactions:
        feats.update(generate_interaction_features(feats))

    return feats


def get_weekly_label(
    price_df: pd.DataFrame,
    spy_df: pd.DataFrame,
    monday: pd.Timestamp,
) -> Optional[float]:
    """Stock's Mon-Fri return minus SPY's, for the week starting `monday`."""
    try:
        friday = monday + timedelta(days=4)
        stock_week = price_df[(price_df.index >= monday) &
                               (price_df.index <= friday + timedelta(days=3))]
        spy_week   = spy_df[(spy_df.index >= monday) &
                             (spy_df.index <= friday + timedelta(days=3))]
        if len(stock_week) < 3 or len(spy_week) < 3:
            return None
        stock_ret = (stock_week["Close"].iloc[-1] / stock_week["Close"].iloc[0] - 1)
        spy_ret   = (spy_week["Close"].iloc[-1] / spy_week["Close"].iloc[0] - 1)
        return float(stock_ret - spy_ret)
    except Exception:
        return None


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 – DATA COLLECTION (checkpointed, memory-safe, per-stock timeout)
# ══════════════════════════════════════════════════════════════════════════════

def _process_symbol_for_collection(
    symbol: str, price_df: pd.DataFrame, spy_df: pd.DataFrame, trading_mondays: List,
    edgar_facts, earnings_dates, args,
) -> list:
    rows = []
    for monday in trading_mondays:
        feats = build_weekly_feature_vector(
            symbol, monday, price_df, spy_df, edgar_facts, earnings_dates,
            include_insider=args.include_insider, include_edgar=args.include_edgar,
            include_earnings_prox=args.include_earnings_proximity,
            include_interactions=args.include_interactions,
        )
        if feats is None:
            continue
        label = get_weekly_label(price_df, spy_df, monday)
        if label is None:
            continue
        feats["excess_return"] = label
        feats["beat_spy"] = int(label >= BEAT_THRESHOLD)
        rows.append(feats)
    return rows


def _scan_existing_checkpoints(checkpoint_dir: str):
    """Version-checked checkpoint scan, mirroring the earnings predictor's
    safe-resume logic: stale/unversioned chunks are flagged and excluded,
    never silently reused."""
    if not checkpoint_dir or not os.path.isdir(checkpoint_dir):
        return [], []
    chunk_files = sorted(glob.glob(os.path.join(checkpoint_dir, "weekly_chunk_*.pkl")))
    matching, stale = [], []
    for path in chunk_files:
        try:
            with open(path, "rb") as f:
                payload = pickle.load(f)
            version = payload.get("schema_version") if isinstance(payload, dict) else None
            if version == FEATURE_SCHEMA_VERSION:
                matching.append(path)
            else:
                stale.append((path, version or "pre-versioning/unknown"))
        except Exception as e:
            stale.append((path, f"unreadable ({e})"))
    return matching, stale


def collect_training_data(
    symbols: List[str],
    max_stocks: int = 200,
    checkpoint_dir: Optional[str] = None,
    args=None,
) -> pd.DataFrame:
    """
    For each stock, iterate over every Monday in the training window, build
    a feature vector as of that Monday morning, and label it with the
    actual Mon-Fri excess return vs SPY.

    Checkpointed every CHECKPOINT_EVERY stocks (schema-versioned, never
    silently resumed from a stale/incompatible prior run), and each chunk
    is converted to a DataFrame (with float32 downcast) as soon as it's
    loaded rather than accumulated as raw dicts — the same memory-safety
    fix that resolved an OOM kill on the earnings predictor.
    """
    print(f"\n{'='*60}\n COLLECTING WEEKLY TRAINING DATA: "
          f"{min(max_stocks, len(symbols))} stocks\n{'='*60}")

    checkpoint_dir = checkpoint_dir or "."
    os.makedirs(checkpoint_dir, exist_ok=True)

    matching, stale = _scan_existing_checkpoints(checkpoint_dir)
    if stale:
        print(f"\n[RECOVERY] {len(stale)} checkpoint(s) are from a different feature "
              f"schema and will be IGNORED:")
        for p, v in stale:
            print(f"  {p}  [schema: {v}, current: {FEATURE_SCHEMA_VERSION}]")
    already_done_symbols = set()
    chunk_dfs = []
    if matching:
        print(f"\n[RECOVERY] Found {len(matching)} matching-schema checkpoint(s) — reloading...")
        for path in matching:
            try:
                with open(path, "rb") as f:
                    payload = pickle.load(f)
                rows = payload["rows"]
                cdf = pd.DataFrame(rows)
                num_cols = cdf.select_dtypes(include=["float64"]).columns
                cdf[num_cols] = cdf[num_cols].astype("float32")
                chunk_dfs.append(cdf)
                already_done_symbols.update(cdf["symbol"].unique().tolist())
                print(f"  ✓ {path}: {len(cdf)} rows, {cdf['symbol'].nunique()} symbols")
            except Exception as e:
                print(f"  ✗ Failed to load {path}: {e}")
        print(f"[RECOVERY] {len(already_done_symbols)} symbols already covered — skipping them.")

    print("[DATA] Downloading SPY price history...")
    spy_ticker = yf.Ticker("SPY")
    spy_df = spy_ticker.history(period=f"{MIN_HISTORY_YEARS + 1}y", auto_adjust=True)
    spy_df.index = pd.to_datetime(spy_df.index).tz_localize(None)
    if spy_df.empty:
        raise ValueError("Could not download SPY data — check internet connection.")
    print(f"[DATA] SPY: {len(spy_df)} trading days loaded")

    start_date = spy_df.index[0]
    end_date   = spy_df.index[-1] - timedelta(days=7)
    all_mondays = pd.date_range(start=start_date, end=end_date, freq="W-MON")
    trading_mondays = [m for m in all_mondays
                       if any((spy_df.index >= m) & (spy_df.index <= m + timedelta(days=4)))]
    print(f"[DATA] Training window: {trading_mondays[0].date()} → {trading_mondays[-1].date()} "
          f"({len(trading_mondays)} weeks)")

    symbols_to_use = [s for s in symbols[:max_stocks] if s not in already_done_symbols]
    print(f"[DATA] {len(symbols_to_use)} symbols left to process "
          f"({len(already_done_symbols)} already covered by checkpoints)")

    all_rows = []
    processed = 0
    chunk_index = len(matching)

    for i, symbol in enumerate(symbols_to_use):
        pct = (i + 1) / max(len(symbols_to_use), 1) * 100
        print(f"[{pct:5.1f}%] {symbol} ({i+1}/{len(symbols_to_use)})...", end=" ", flush=True)

        try:
            ticker   = yf.Ticker(symbol)
            price_df = ticker.history(period=f"{MIN_HISTORY_YEARS + 1}y", auto_adjust=True)
            price_df.index = pd.to_datetime(price_df.index).tz_localize(None)
            if len(price_df) < 252:
                print("insufficient history")
                continue

            edgar_facts = None
            if args.include_edgar and _EP is not None:
                try:
                    edgar_facts = _EP._fetch_edgar_facts(symbol)
                except Exception:
                    pass

            earnings_dates = None
            if args.include_earnings_proximity and _EP is not None:
                try:
                    ed = _EP._fetch_earnings_dates_yf(ticker, MIN_HISTORY_YEARS + 1)
                    if ed is not None and not ed.empty:
                        earnings_dates = [pd.Timestamp(d) for d in ed.index]
                except Exception:
                    pass

            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(
                    _process_symbol_for_collection, symbol, price_df, spy_df,
                    trading_mondays, edgar_facts, earnings_dates, args,
                )
                try:
                    stock_rows = future.result(timeout=args.stock_timeout)
                except FuturesTimeout:
                    print(f"timed out (>{args.stock_timeout}s) — skipping")
                    continue

            if not stock_rows:
                print("no usable weeks")
                continue

            pos_rate = sum(1 for r in stock_rows if r["beat_spy"] == 1) / len(stock_rows) * 100
            print(f"{len(stock_rows)} weeks | {pos_rate:.0f}% beat SPY")
            all_rows.extend(stock_rows)
            processed += 1
            time.sleep(0.2)

        except KeyboardInterrupt:
            print("\n[INFO] Interrupted. Using data collected so far.")
            break
        except Exception as e:
            print(f"error: {e}")
            continue

        if (i + 1) % CHECKPOINT_EVERY == 0 and all_rows:
            chunk_index += 1
            chunk_path = os.path.join(checkpoint_dir, f"weekly_chunk_{chunk_index}.pkl")
            with open(chunk_path, "wb") as f:
                pickle.dump({"schema_version": FEATURE_SCHEMA_VERSION, "rows": all_rows}, f, protocol=4)
            print(f"[CHECKPOINT] Saved {len(all_rows)} rows to {chunk_path}, clearing RAM...")
            cdf = pd.DataFrame(all_rows)
            num_cols = cdf.select_dtypes(include=["float64"]).columns
            cdf[num_cols] = cdf[num_cols].astype("float32")
            chunk_dfs.append(cdf)
            all_rows = []
            import gc; gc.collect()

    if all_rows:
        cdf = pd.DataFrame(all_rows)
        num_cols = cdf.select_dtypes(include=["float64"]).columns
        cdf[num_cols] = cdf[num_cols].astype("float32")
        chunk_dfs.append(cdf)

    if not chunk_dfs:
        raise ValueError("No training data collected.")

    df = pd.concat(chunk_dfs, ignore_index=True, sort=False)
    print(f"\n[DATA] Collected {len(df)} weekly observations "
          f"({processed} newly processed + checkpoint reloads)")
    print(f"[DATA] Positive rate (beat SPY ≥1.5%): {df['beat_spy'].mean()*100:.1f}%")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 – SECTOR FEATURES
# Sector CODE (categorical) is fine to compute on the full dataset — it's
# just a label mapping, not a statistic derived from outcomes. The Z-SCORE
# statistics (mean/std per sector) are intentionally NOT computed here
# anymore — that used to leak future weeks into past rows' z-scores. They're
# now computed inside train_model(), from the training split only.
# ══════════════════════════════════════════════════════════════════════════════

def add_sector_labels(df: pd.DataFrame, symbol_sector_map: Dict[str, str]) -> pd.DataFrame:
    df["sector"] = df["symbol"].map(symbol_sector_map).fillna("Unknown")
    sector_cat = df["sector"].astype("category")
    df["sector_code"] = sector_cat.cat.codes
    df.attrs["sector_categories"] = list(sector_cat.cat.categories)
    print(f"[FEATURES] Sector labels added ({df['sector'].nunique()} sectors)")
    return df


def _fetch_sector_one(symbol: str) -> str:
    """FIXED: was reading `.sector` off yfinance's fast_info object, which
    doesn't have a sector field — every stock silently landed on "Unknown".
    Uses the real `.info` dict instead (slower, but actually returns a
    sector)."""
    try:
        return yf.Ticker(symbol).info.get("sector", "Unknown") or "Unknown"
    except Exception:
        return "Unknown"


def fetch_sector_map(symbols: List[str], stock_timeout: int = STOCK_TIMEOUT_SEC) -> Dict[str, str]:
    """Fetch sector for each symbol (cached to avoid re-fetching), with a
    per-stock timeout so one hanging .info call can't stall the whole run."""
    cache_file = "sector_cache.json"
    cache: Dict[str, str] = {}

    if os.path.exists(cache_file):
        try:
            with open(cache_file) as f:
                cache = json.load(f)
            print(f"[DATA] Loaded sector cache ({len(cache)} symbols)")
        except Exception:
            print(f"[DATA] sector_cache.json was corrupt/unreadable — starting fresh.")
            cache = {}

    missing = [s for s in symbols if s not in cache]
    if missing:
        print(f"[DATA] Fetching sectors for {len(missing)} symbols...")
        for i, sym in enumerate(missing):
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(_fetch_sector_one, sym)
                try:
                    cache[sym] = future.result(timeout=stock_timeout)
                except FuturesTimeout:
                    cache[sym] = "Unknown"
            if i % 50 == 0 and i > 0:
                print(f"  {i}/{len(missing)}...")
                try:
                    with open(cache_file, "w") as f:
                        json.dump(cache, f)
                except Exception:
                    pass
            time.sleep(0.05)
        try:
            with open(cache_file, "w") as f:
                json.dump(cache, f)
        except Exception:
            pass

    return cache


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 – TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def make_pipeline(clf) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("model",   clf),
    ])


def print_nan_coverage_report(X_all: pd.DataFrame, threshold: float) -> List[str]:
    """Same idea as the earnings predictor's [NaN REPORT] — surfaces exactly
    which features are actually populated before feature selection ever
    sees them, instead of silently fillna(0)-ing everything (which makes a
    structurally-missing ratio feature like price_to_ma200 for a young
    stock look identical to "the ratio is genuinely 0", a meaningless
    value).

    Also filters ix2_A_x_B interaction columns to only those where BOTH
    base features A and B individually clear the same coverage bar —
    interactions between two sparsely-covered features are noise×noise,
    same fix as earnings_predictor.py's full_train()."""
    nan_frac = X_all.isna().mean()
    print(f"\n[NaN REPORT] Feature coverage across {len(X_all)} weekly observations:")
    n_shown = 0
    for feat, frac in nan_frac.sort_values(ascending=False).items():
        if frac > 0:
            flag = "✓" if frac < 0.05 else "~" if frac < 0.30 else "⚠" if frac < 0.60 else "✗"
            if n_shown < 200:   # interactions can number in the hundreds — cap the printout
                print(f"  {flag} {feat:<40s} {(1-frac)*100:>6.1f}% real")
            n_shown += 1
    if n_shown > 200:
        print(f"  ... and {n_shown-200} more (truncated for readability)")

    well_covered = set(nan_frac[nan_frac < threshold].index.tolist())
    keep_cols = []
    ix_dropped = 0
    for col in X_all.columns:
        if not col.startswith("ix2_"):
            if col in well_covered:
                keep_cols.append(col)
            continue
        parts = col[4:].split("_x_")
        # base feature names can themselves contain underscores — find the
        # split point where both halves are actually known base columns
        found = False
        idx = 0
        body = col[4:]
        while True:
            idx = body.find("_x_", idx)
            if idx == -1:
                break
            left, right = body[:idx], body[idx+3:]
            if left in well_covered and right in well_covered:
                keep_cols.append(col)
                found = True
                break
            idx += 1
        if not found:
            ix_dropped += 1

    print(f"[PREP] Kept {len(keep_cols)}/{len(nan_frac)} features "
          f"(dropped {len(nan_frac)-len(keep_cols)} total, {ix_dropped} of them "
          f"interactions between under-covered features; threshold: "
          f">={threshold*100:.0f}% NaN)")
    return keep_cols


def select_features(X: pd.DataFrame, y: pd.Series, mi_prefilter: int = 200) -> List[str]:
    """
    Autonomous feature selection via mutual info + RF importance + RFE.

    Pre-filters to the top `mi_prefilter` candidates by mutual information
    before the Random Forest importance fit. With interaction features in
    play, candidate count can run into the hundreds, and this dataset's row
    count (up to ~260k observations) is far larger than the earnings
    model's — fitting RF importance on everything unfiltered would be slow
    enough to matter. Same fix earnings_predictor.py uses (there: top-300
    before its RF step) for the same reason.
    """
    print("\n[STRATEGY DISCOVERY] Selecting best features...")
    candidates = list(X.columns)
    X_filled = X.fillna(X.median(numeric_only=True)).fillna(0)

    mi_scores = mutual_info_classif(X_filled, y, random_state=42)
    mi_rank   = dict(zip(candidates, mi_scores))

    if len(candidates) > mi_prefilter:
        pre_ranked = sorted(candidates, key=lambda f: mi_rank.get(f, 0), reverse=True)[:mi_prefilter]
        print(f"  Pre-filtered {len(candidates)} -> top {mi_prefilter} candidates by MI for the RF step")
    else:
        pre_ranked = candidates

    rf = RandomForestClassifier(n_estimators=100, max_depth=6,
                                 class_weight="balanced", random_state=42, n_jobs=-1)
    rf.fit(X_filled[pre_ranked], y)
    rf_rank = dict(zip(pre_ranked, rf.feature_importances_))

    combined = {f: mi_rank.get(f, 0) * 2 + rf_rank.get(f, 0) for f in pre_ranked}
    top_features = sorted(combined, key=combined.get, reverse=True)[:30]

    rfe_est = LogisticRegression(max_iter=500, class_weight="balanced", C=0.1)
    rfe = RFE(rfe_est, n_features_to_select=15, step=3)
    X_top = X[top_features].fillna(X[top_features].median(numeric_only=True)).fillna(0)
    rfe.fit(X_top, y)
    rfe_selected = [top_features[i] for i, s in enumerate(rfe.support_) if s]

    selected = list(dict.fromkeys(top_features[:20] + rfe_selected))[:25]

    print(f"  Selected {len(selected)} features:")
    for rank, f in enumerate(selected[:15], 1):
        print(f"    {rank:2d}. {f:35s} score={combined[f]:.3f}")
    if len(selected) > 15:
        print(f"    ... and {len(selected)-15} more")

    return selected


def compute_sector_stats(dataset: pd.DataFrame, idx, cols: List[str]) -> Dict:
    """Sector mean/std computed ONLY from the given index (the training
    split) — this is the fix for the lookahead leak where these stats used
    to be computed across the whole dataset, future weeks included."""
    sub = dataset.loc[idx]
    stats: Dict = {}
    for col in cols:
        if col not in sub.columns:
            continue
        grouped = sub.groupby("sector")[col].agg(["mean", "std"])
        for sec_name, row in grouped.iterrows():
            stats.setdefault(sec_name, {})[col] = {
                "mean": float(row["mean"]) if not pd.isna(row["mean"]) else 0.0,
                "std":  float(row["std"])  if not pd.isna(row["std"])  else 0.0,
            }
    return stats


def apply_sector_z(df_subset: pd.DataFrame, sector_stats: Dict, cols: List[str]) -> pd.DataFrame:
    out = {}
    for col in cols:
        if col not in df_subset.columns:
            continue
        means = df_subset["sector"].map(lambda s: sector_stats.get(s, {}).get(col, {}).get("mean", 0.0))
        stds  = df_subset["sector"].map(lambda s: sector_stats.get(s, {}).get(col, {}).get("std", 0.0))
        z = (df_subset[col] - means) / stds.replace(0, np.nan)
        out[f"{col}_sector_z"] = z.fillna(0.0)
    return pd.DataFrame(out, index=df_subset.index)


SECTOR_Z_COLS = ["vol_21d", "vol_63d", "ret_3m", "rel_3m", "insider_net_ratio", "revenue_growth_yoy"]


def train_best_model_weekly(
    X_train: pd.DataFrame, y_train: pd.Series, sample_weights: Optional[np.ndarray] = None,
) -> Tuple[Pipeline, Dict]:
    """
    Benchmark GradientBoosting / RandomForest / ExtraTrees / LogisticRegression
    via 5-fold CV, keep whichever clear the mean-minus-1%% bar, soft-vote
    ensemble the winners, calibrate. Factored out from train_model() so the
    recursive walk-forward trainer can call the exact same training logic
    per fold instead of a separately-maintained copy.
    """
    candidates = {
        "GradientBoosting":  GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            min_samples_leaf=20, subsample=0.8, random_state=42),
        "RandomForest":      RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=15,
            class_weight="balanced", random_state=42, n_jobs=-1),
        "ExtraTrees":        ExtraTreesClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=15,
            class_weight="balanced", random_state=42, n_jobs=-1),
        "LogisticRegression": LogisticRegression(
            max_iter=1000, class_weight="balanced", C=0.05),
    }

    print(f"\n[TRAINING] Model selection...")
    cv  = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results: Dict[str, float] = {}
    for name, clf in candidates.items():
        try:
            pipe   = make_pipeline(clf)
            scores = cross_val_score(pipe, X_train, y_train,
                                     cv=cv, scoring="roc_auc", n_jobs=-1)
            cv_results[name] = float(scores.mean())
            print(f"  {name:22s}  AUC={scores.mean():.3f} ± {scores.std():.3f}")
        except Exception as e:
            print(f"  {name:22s}  FAILED: {e}")
            cv_results[name] = 0.0

    baseline = max(0.52, np.mean(list(cv_results.values())) - 0.01)
    winners  = {n: a for n, a in cv_results.items() if a >= baseline}
    if not winners:
        best = max(cv_results, key=cv_results.get)
        winners = {best: cv_results[best]}
    print(f"\n  Selected: {list(winners.keys())}")

    if len(winners) == 1:
        name       = list(winners.keys())[0]
        final_clf  = candidates[name]
        pipeline   = make_pipeline(final_clf)
    else:
        from sklearn.ensemble import VotingClassifier
        total_auc  = sum(winners.values())
        estimators = [(n, make_pipeline(candidates[n])) for n in winners]
        weights_vc = [winners[n] / total_auc for n in winners]
        pipeline   = Pipeline([
            ("ensemble", VotingClassifier(estimators=estimators, voting="soft", weights=weights_vc)),
        ])

    calib_method = "isotonic" if len(X_train) >= 1000 else "sigmoid"
    calibrated   = CalibratedClassifierCV(pipeline, method=calib_method, cv=3)
    print(f"  Calibration: {calib_method}")
    try:
        calibrated.fit(X_train, y_train, sample_weight=sample_weights)
    except TypeError:
        calibrated.fit(X_train, y_train)

    return calibrated, {"cv_results": cv_results, "selected_models": list(winners.keys())}


def train_model(dataset: pd.DataFrame, nan_threshold: float) -> Tuple[Pipeline, List[str], Dict]:
    """Full training pipeline with walk-forward evaluation."""
    print(f"\n{'='*60}\n TRAINING PIPELINE\n{'='*60}")

    dataset_sorted = dataset.sort_values("monday").reset_index(drop=True)
    split_idx = int(len(dataset_sorted) * (1 - WALKFORWARD_PCT))
    train_idx = dataset_sorted.index[:split_idx]
    wf_idx    = dataset_sorted.index[split_idx:]

    # ── Sector z-scores computed from TRAIN split ONLY (the lookahead fix) ──
    sector_stats = compute_sector_stats(dataset_sorted, train_idx, SECTOR_Z_COLS)
    z_all = apply_sector_z(dataset_sorted, sector_stats, SECTOR_Z_COLS)
    dataset_sorted = pd.concat([dataset_sorted, z_all], axis=1)

    drop_cols = {"symbol", "monday", "excess_return", "beat_spy", "sector"}
    feature_cols = [c for c in dataset_sorted.columns if c not in drop_cols]
    X_all = dataset_sorted[feature_cols].apply(pd.to_numeric, errors="coerce")
    y_all = dataset_sorted["beat_spy"].copy()

    print(f"[PREP] {len(feature_cols)} candidate features | {len(dataset_sorted)} weekly observations")
    print(f"[CLASS] Positive rate: {y_all.mean()*100:.1f}% (beat SPY ≥{BEAT_THRESHOLD*100:.1f}%)")

    keep_cols = print_nan_coverage_report(X_all, nan_threshold)
    X_all = X_all[keep_cols]

    X_train = X_all.loc[train_idx]
    y_train = y_all.loc[train_idx]
    X_wf    = X_all.loc[wf_idx]
    y_wf    = y_all.loc[wf_idx]
    dates_wf = dataset_sorted.loc[wf_idx, "monday"].values

    print(f"[SPLIT] Train: {len(X_train)} obs | Walk-forward eval: {len(X_wf)} obs "
          f"({WALKFORWARD_PCT*100:.0f}% most recent)")

    all_dates = pd.to_datetime(dataset_sorted.loc[train_idx, "monday"])
    now_ts    = pd.Timestamp.now()
    one_year  = pd.Timedelta(days=365)
    weights = np.where(
        all_dates >= now_ts - one_year, 5.0,
        np.where(all_dates >= now_ts - 2 * one_year, 3.0, 1.0)
    )

    selected = select_features(X_train, y_train)
    X_train_sel = X_train[selected]
    X_wf_sel    = X_wf[selected]
    X_all_sel   = X_all[selected]

    calibrated, model_report = train_best_model_weekly(X_train_sel, y_train, sample_weights=weights)
    cv_results = model_report["cv_results"]
    winners = {n: cv_results[n] for n in model_report["selected_models"]}

    print(f"\n[WALK-FORWARD EVALUATION] Simulating weekly Monday picks...")
    wf_probs  = calibrated.predict_proba(X_wf_sel.fillna(X_wf_sel.median(numeric_only=True)).fillna(0))[:, 1]
    wf_df = pd.DataFrame({
        "symbol": dataset_sorted.loc[wf_idx, "symbol"].values,
        "monday": dates_wf, "prob": wf_probs, "beat_spy": y_wf.values,
    })

    weekly_hit_rates = []
    for wk in sorted(wf_df["monday"].unique()):
        week_data = wf_df[wf_df["monday"] == wk].sort_values("prob", ascending=False)
        if len(week_data) < TOP_N:
            continue
        weekly_hit_rates.append(week_data.head(TOP_N)["beat_spy"].mean())

    wf_hit_rate_mean = float(np.mean(weekly_hit_rates)) if weekly_hit_rates else 0.0
    wf_hit_rate_std  = float(np.std(weekly_hit_rates))  if weekly_hit_rates else 0.0
    base_rate        = float(y_wf.mean())

    print(f"\n  Walk-forward results ({len(weekly_hit_rates)} weeks simulated):")
    print(f"  Average Top-{TOP_N} weekly hit rate: {wf_hit_rate_mean*100:.1f}% ± {wf_hit_rate_std*100:.1f}%")
    print(f"  Base rate (random stock): {base_rate*100:.1f}%")
    print(f"  Lift over random:         {(wf_hit_rate_mean - base_rate)*100:+.1f}%")

    try:
        wf_auc = roc_auc_score(y_wf, wf_probs)
        wf_ap  = average_precision_score(y_wf, wf_probs)
        print(f"  Walk-forward AUC:         {wf_auc:.3f}")
        print(f"  Walk-forward Avg Prec:    {wf_ap:.3f}")
    except Exception:
        wf_auc = wf_ap = np.nan

    print(f"\n[FINAL] Retraining on full dataset...")
    # Full-dataset sector stats + recency weights for the deployable model —
    # still fine to use everything here since this final fit isn't being
    # evaluated for leakage, only the walk-forward step above needed the
    # train-only split.
    full_sector_stats = compute_sector_stats(dataset_sorted, dataset_sorted.index, SECTOR_Z_COLS)
    full_weights = np.where(
        pd.to_datetime(dataset_sorted["monday"]) >= now_ts - one_year, 5.0,
        np.where(pd.to_datetime(dataset_sorted["monday"]) >= now_ts - 2 * one_year, 3.0, 1.0)
    )
    try:
        calibrated.fit(X_all_sel, y_all, sample_weight=full_weights)
    except TypeError:
        calibrated.fit(X_all_sel, y_all)
    print("  ✓ Final model ready")

    report = {
        "selected_features": selected,
        "cv_results": cv_results,
        "selected_models": list(winners.keys()),
        "wf_hit_rate_mean": wf_hit_rate_mean,
        "wf_hit_rate_std": wf_hit_rate_std,
        "wf_base_rate": base_rate,
        "wf_n_weeks": len(weekly_hit_rates),
        "wf_auc": wf_auc,
        "wf_avg_precision": wf_ap,
        "beat_threshold": BEAT_THRESHOLD,
        "top_n": TOP_N,
        "sector_stats": full_sector_stats,
        "sector_categories": dataset.attrs.get("sector_categories", []),
        "sector_z_cols": SECTOR_Z_COLS,
        "trained_at": str(datetime.now()),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
    }
    return calibrated, selected, report


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 – PREDICTION
# ══════════════════════════════════════════════════════════════════════════════

def _score_one_symbol(symbol, price_df, spy_df, monday, edgar_facts, earnings_dates,
                       sector, features, sector_stats, model, args) -> Optional[Dict]:
    feats = build_weekly_feature_vector(
        symbol, monday, price_df, spy_df, edgar_facts, earnings_dates,
        include_insider=args.include_insider, include_edgar=args.include_edgar,
        include_earnings_prox=args.include_earnings_proximity,
        include_interactions=args.include_interactions,
    )
    if feats is None:
        return None
    feats["sector"] = sector

    z_row = apply_sector_z(pd.DataFrame([feats]), sector_stats, SECTOR_Z_COLS)
    feats.update(z_row.iloc[0].to_dict())

    feat_df = pd.DataFrame([feats])
    for f in features:
        if f not in feat_df.columns:
            feat_df[f] = np.nan
    feat_df = feat_df[features].apply(pd.to_numeric, errors="coerce")
    feat_df = feat_df.fillna(feat_df.median(numeric_only=True)).fillna(0.0)

    prob = model.predict_proba(feat_df)[0][1]
    return {
        "Symbol": symbol, "Sector": sector, "Prob Beat SPY": round(prob, 3),
        "RSI": round(feats.get("rsi", 50), 1),
        "Rel Str 1W": round(feats.get("rel_1w", 0) * 100, 2),
        "Rel Str 1M": round(feats.get("rel_1m", 0) * 100, 2),
        "Vol Regime": round(feats.get("vol_ratio", 1.0), 2),
        "Price vs MA50": round(feats.get("price_to_ma50", 1.0), 3),
        "52W Position": round(feats.get("price_in_52w", 0.5), 2),
        "Days to Earnings": (round(feats["trading_days_to_earnings"])
                              if not np.isnan(feats.get("trading_days_to_earnings", np.nan)) else None),
    }


def predict_this_week(
    model: Pipeline, features: List[str], symbols: List[str], report: Dict, args,
) -> pd.DataFrame:
    """Score all S&P 1000 stocks as of this Monday morning, Top N output."""
    print(f"\n{'='*60}\n SCORING {len(symbols)} STOCKS FOR THIS WEEK\n{'='*60}")

    spy_ticker = yf.Ticker("SPY")
    spy_df = spy_ticker.history(period="2y", auto_adjust=True)
    spy_df.index = pd.to_datetime(spy_df.index).tz_localize(None)

    monday = pd.Timestamp(datetime.today().date())
    while monday.weekday() != 0:
        monday -= timedelta(days=1)

    results = []
    sector_stats = report.get("sector_stats", {})

    for i, symbol in enumerate(symbols):
        try:
            ticker   = yf.Ticker(symbol)
            price_df = ticker.history(period="2y", auto_adjust=True)
            price_df.index = pd.to_datetime(price_df.index).tz_localize(None)
            if price_df.empty or len(price_df) < 60:
                continue

            edgar_facts = None
            if args.include_edgar and _EP is not None:
                try:
                    edgar_facts = _EP._fetch_edgar_facts(symbol)
                except Exception:
                    pass

            earnings_dates = None
            if args.include_earnings_proximity:
                earnings_dates = get_upcoming_earnings_dates(ticker)

            try:
                sector = ticker.info.get("sector", "Unknown") or "Unknown"
            except Exception:
                sector = "Unknown"

            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(
                    _score_one_symbol, symbol, price_df, spy_df, monday,
                    edgar_facts, earnings_dates, sector, features, sector_stats, model, args,
                )
                try:
                    result = future.result(timeout=args.stock_timeout)
                except FuturesTimeout:
                    print(f"  {symbol}: timed out — skipping")
                    continue

            if result is not None:
                results.append(result)

            if (i + 1) % 50 == 0:
                print(f"  Scored {i+1}/{len(symbols)}...")
            time.sleep(0.1)

        except Exception:
            continue

    if not results:
        print("[ERROR] No stocks scored.")
        return pd.DataFrame()

    df = pd.DataFrame(results).sort_values("Prob Beat SPY", ascending=False)
    return df.head(TOP_N)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7 – SAVE / LOAD
# ══════════════════════════════════════════════════════════════════════════════

def save_model(model, features, report, path=MODEL_FILE):
    with open(path, "wb") as f:
        pickle.dump({"model": model, "features": features, "report": report}, f)
    print(f"[SAVE] Model saved to {path}")


def load_model_file(path=MODEL_FILE):
    with open(path, "rb") as f:
        data = pickle.load(f)
    print(f"[LOAD] Model loaded from {path}")
    return data["model"], data["features"], data["report"]


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 8 – DISPLAY & REPORT
# ══════════════════════════════════════════════════════════════════════════════

def display_report(top10: pd.DataFrame, report: Dict):
    week_start = datetime.today().date()
    while week_start.weekday() != 0:
        week_start -= timedelta(days=1)
    week_end = week_start + timedelta(days=4)

    print(f"\n{'='*70}\n TOP {TOP_N} PICKS — WEEK OF {week_start} → {week_end}")
    print(f" Target: beat SPY by ≥{BEAT_THRESHOLD*100:.1f}% this Mon-Fri\n{'='*70}")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 120)
    print(top10.to_string(index=False))
    print(f"{'='*70}")

    print(f"\n{'='*70}\n MODEL ACCURACY REPORT (walk-forward, most recent "
          f"{WALKFORWARD_PCT*100:.0f}% of training weeks)\n{'='*70}")
    print(f"  Weeks evaluated:          {report.get('wf_n_weeks', 'N/A')}")
    hit  = report.get('wf_hit_rate_mean', 0)
    std  = report.get('wf_hit_rate_std', 0)
    base = report.get('wf_base_rate', 0)
    print(f"  Avg Top-{TOP_N} hit rate/week:  {hit*100:.1f}% ± {std*100:.1f}%")
    print(f"  Base rate (random pick):   {base*100:.1f}%")
    print(f"  Lift vs random:            {(hit-base)*100:+.1f}%")
    print(f"  Walk-forward AUC:          {report.get('wf_auc', 'N/A'):.3f}"
          if isinstance(report.get('wf_auc'), float) else f"  Walk-forward AUC:          N/A")
    print(f"  Models used:               {', '.join(report.get('selected_models', []))}")
    print(f"  Features used:             {len(report.get('selected_features', []))}")
    print(f"  Trained at:                {report.get('trained_at', 'N/A')}")
    print(f"{'='*70}")
    print(f"\nRemember: past accuracy does not guarantee future results.")
    print(f"Use as one input among many. All investing involves risk.\n")

    top10.to_csv("weekly_picks.csv", index=False)
    print(f"[SAVE] Picks saved to weekly_picks.csv")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 9 – MAIN
# ══════════════════════════════════════════════════════════════════════════════

def _prompt(text: str, cli_value=None) -> str:
    if cli_value is not None:
        print(f"{text}{cli_value}  (from CLI)")
        return str(cli_value)
    return input(text).strip()


def _parse_args():
    import argparse
    p = argparse.ArgumentParser(description="Weekly Stock Outperformance Predictor")
    p.add_argument("--load-model", default=None, help="y/n")
    p.add_argument("--model-path", default=None)
    p.add_argument("--max-stocks", default=None, help="int or 'all'")
    p.add_argument("--save-model", default=None, help="y/n")
    p.add_argument("--non-interactive", action="store_true")
    p.add_argument("--checkpoint-dir", default=".")
    p.add_argument("--delete-checkpoints", action="store_true", default=False,
                    help="Delete checkpoint chunks after a successful training run. "
                         "OFF by default — collection can take hours.")
    p.add_argument("--stock-timeout", type=int, default=STOCK_TIMEOUT_SEC)
    p.add_argument("--nan-threshold", type=float, default=NAN_COVERAGE_THRESHOLD,
                    help="Drop features with >= this fraction NaN")
    p.add_argument("--earnings-predictor-path", default=None,
                    help="Path to earnings_predictor.py, to reuse its insider/EDGAR/"
                         "earnings-date functions instead of technical+sector only")
    p.add_argument("--include-insider", action="store_true", default=True)
    p.add_argument("--include-edgar", action="store_true", default=True)
    p.add_argument("--include-earnings-proximity", action="store_true", default=True)
    p.add_argument("--include-interactions", action="store_true", default=True,
                    help="Generate pairwise (ix2_A_x_B) interaction features. "
                         "OFF this makes select_features() much faster on large datasets.")
    args, _ = p.parse_known_args()
    if args.non_interactive:
        args.load_model = args.load_model or "y"
        args.max_stocks = args.max_stocks or "all"
        args.save_model = args.save_model or "y"
    return args


def main():
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║           WEEKLY STOCK OUTPERFORMANCE PREDICTOR  v2                         ║
╚══════════════════════════════════════════════════════════════════════════════╝
""")
    args = _parse_args()
    _load_ep_module(args.earnings_predictor_path)

    model_path = args.model_path or MODEL_FILE
    symbols    = get_sp1000_symbols()

    model = features = report = None

    if os.path.exists(model_path):
        ans = _prompt(f"Found saved model at {model_path}. Load it? (y/n): ", args.load_model)
        if ans.lower() == "y":
            try:
                model, features, report = load_model_file(model_path)
            except Exception as e:
                print(f"[WARN] Could not load model: {e}. Will retrain.")

    if model is None:
        try:
            n = _prompt(
                f"How many stocks to train on? "
                f"(default 200, 'all' for full S&P 1000 [{len(symbols)}]): ",
                args.max_stocks
            )
            max_stocks = len(symbols) if (n.lower() == "all") else int(n or 200)
            max_stocks = max(20, min(max_stocks, len(symbols)))
        except Exception:
            max_stocks = 200

        sector_map = fetch_sector_map(symbols[:max_stocks], stock_timeout=args.stock_timeout)
        dataset = collect_training_data(symbols, max_stocks=max_stocks,
                                         checkpoint_dir=args.checkpoint_dir, args=args)
        dataset = add_sector_labels(dataset, sector_map)
        model, features, report = train_model(dataset, nan_threshold=args.nan_threshold)

        ans = _prompt("\nSave trained model? (y/n, default y): ", args.save_model)
        if ans.lower() != "n":
            save_model(model, features, report, model_path)
            try:
                from google.colab import files
                files.download(model_path)
            except ImportError:
                print(f"[INFO] Model saved locally at: {model_path}")
            except Exception:
                pass

        if args.delete_checkpoints:
            matching, _ = _scan_existing_checkpoints(args.checkpoint_dir)
            for p in matching:
                try:
                    os.remove(p)
                except Exception:
                    pass
            print("[CLEANUP] Checkpoint files deleted.")
        else:
            print("[INFO] Checkpoint files kept — pass --delete-checkpoints to auto-remove them.")

    top10 = predict_this_week(model, features, symbols, report, args)

    if top10.empty:
        print("[ERROR] No predictions generated.")
        return

    display_report(top10, report)


if __name__ == "__main__":
    main()