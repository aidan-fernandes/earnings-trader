"""
╔══════════════════════════════════════════════════════════════════════════════╗
║           EARNINGS PREDICTOR — LIVE RUNNER                                  ║
║                                                                             ║
║  Load a saved earnings_model.pkl and score upcoming earnings.               ║
║  No training — just predictions. Run on any schedule you want.             ║
╚══════════════════════════════════════════════════════════════════════════════╝

USAGE:
    python earnings_live.py
    python earnings_live.py --model-path C:\\path\\to\\earnings_model.pkl
    python earnings_live.py --days-ahead 14
    python earnings_live.py --non-interactive --days-ahead 14
"""

import os
import sys
import time
import pickle
import warnings
import argparse

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from datetime import datetime, timedelta
from typing import Dict, List, Optional

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_MODEL_PATH = os.path.join(os.getcwd(), "earnings_model.pkl")
ALPHA_VANTAGE_KEY  = os.getenv("ALPHA_VANTAGE_KEY", "")    # set as a GitHub Secret / Windows env var
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")   # not used by this script
MIN_MARKET_CAP     = 25_000_000    # $25M minimum
# ─────────────────────────────────────────────────────────────────────────────

try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except ImportError:
    TEXTBLOB_AVAILABLE = False


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — LOAD MODEL
# ══════════════════════════════════════════════════════════════════════════════

def load_model(path: str):
    if not os.path.exists(path):
        print(f"[ERROR] Model file not found: {path}")
        print(f"  Make sure earnings_model.pkl is in the same folder,")
        print(f"  or pass the full path with --model-path.")
        sys.exit(1)
    with open(path, "rb") as f:
        payload = pickle.load(f)
    pipeline = payload.get("pipeline")
    features = payload.get("features")
    report   = payload.get("report", {})
    print(f"[LOAD] Model loaded from {path}")
    print(f"  Trained at:    {report.get('trained_at', 'unknown')}")
    print(f"  Features:      {len(features)}")
    print(f"  CV AUC:        {report.get('cv_roc_auc_mean', 'N/A')}")
    print(f"  Test AUC:      {report.get('test_roc_auc', 'N/A')}")
    print(f"  Threshold:     {report.get('optimal_threshold', 0.5)}")
    return pipeline, features, report


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — UNIVERSE
# ══════════════════════════════════════════════════════════════════════════════

def get_all_symbols() -> List[str]:
    """Fetch S&P 500 + NASDAQ symbols."""
    symbols = set()
    try:
        url = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/master/data/constituents.csv"
        df  = pd.read_csv(url)
        symbols.update(df["Symbol"].tolist())
        print(f"[DATA] Loaded {len(symbols)} S&P 500 symbols")
    except Exception as e:
        print(f"[WARN] S&P 500 fetch failed: {e}")

    try:
        url = "https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=5000&exchange=NASDAQ"
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = requests.get(url, headers=headers, timeout=15)
        rows = resp.json().get("data", {}).get("table", {}).get("rows", [])
        nasdaq_syms = [r["symbol"] for r in rows if r.get("symbol")]
        symbols.update(nasdaq_syms)
        print(f"[DATA] Added {len(nasdaq_syms)} NASDAQ symbols")
    except Exception as e:
        print(f"[WARN] NASDAQ fetch failed: {e}")

    symbols = [s.replace(".", "-") for s in symbols
               if isinstance(s, str) and len(s) <= 5]
    print(f"[DATA] Total universe: {len(symbols)} symbols")
    return sorted(set(symbols))


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — EARNINGS CALENDAR
# ══════════════════════════════════════════════════════════════════════════════

def get_upcoming_earnings_calendar(symbols: List[str], days_ahead: int = 30) -> pd.DataFrame:
    """Fetch upcoming earnings using Nasdaq API with yfinance fallback."""
    print(f"\n[CALENDAR] Fetching earnings for next {days_ahead} days...")
    today     = datetime.today()
    end_date  = today + timedelta(days=days_ahead)
    events    = []

    # Primary: Nasdaq API
    for offset in range(days_ahead + 1):
        date_str = (today + timedelta(days=offset)).strftime("%Y-%m-%d")
        try:
            url  = f"https://api.nasdaq.com/api/calendar/earnings?date={date_str}"
            headers = {"User-Agent": "Mozilla/5.0"}
            resp = requests.get(url, headers=headers, timeout=10)
            data = resp.json().get("data", {})
            rows = data.get("rows", []) if data else []
            for row in rows:
                sym = row.get("symbol", "").strip()
                if sym and sym in set(symbols):
                    events.append({
                        "symbol":       sym,
                        "earnings_date": date_str,
                        "days_until":   offset,
                        "eps_estimate": row.get("epsForecast", ""),
                        "time":         row.get("time", ""),
                    })
            time.sleep(0.1)
        except Exception:
            continue

    if not events:
        print("[WARN] Nasdaq calendar returned nothing — trying yfinance fallback...")
        for sym in symbols[:200]:
            try:
                cal = yf.Ticker(sym).calendar
                if isinstance(cal, dict) and "Earnings Date" in cal:
                    dates = cal["Earnings Date"]
                    if not isinstance(dates, list):
                        dates = [dates]
                    for d in dates:
                        dt = pd.Timestamp(d).tz_localize(None)
                        if today <= dt.to_pydatetime() <= end_date:
                            events.append({
                                "symbol":        sym,
                                "earnings_date": dt.strftime("%Y-%m-%d"),
                                "days_until":    (dt.to_pydatetime() - today).days,
                            })
            except Exception:
                continue
            time.sleep(0.05)

    if not events:
        return pd.DataFrame()

    df = pd.DataFrame(events).drop_duplicates(subset=["symbol", "earnings_date"])
    df = df.sort_values("days_until")
    print(f"[CALENDAR] Found {len(df)} upcoming earnings events")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — FEATURE ENGINEERING (minimal, matches training)
# ══════════════════════════════════════════════════════════════════════════════

def compute_technical_features(symbol: str, as_of_date, price_df: pd.DataFrame) -> Dict:
    """Compute technical features as of a given date."""
    feats = {}
    try:
        hist  = price_df[price_df.index < pd.Timestamp(as_of_date)].copy()
        if len(hist) < 30:
            return feats
        close  = hist["Close"]
        volume = hist["Volume"]
        price  = close.iloc[-1]

        feats["ret_1d"]   = close.pct_change(1).iloc[-1]
        feats["ret_5d"]   = close.pct_change(5).iloc[-1]   if len(close) >= 5   else np.nan
        feats["ret_10d"]  = close.pct_change(10).iloc[-1]  if len(close) >= 10  else np.nan
        feats["ret_20d"]  = close.pct_change(20).iloc[-1]  if len(close) >= 20  else np.nan
        feats["ret_50d"]  = close.pct_change(50).iloc[-1]  if len(close) >= 50  else np.nan
        feats["ret_252d"] = close.pct_change(252).iloc[-1] if len(close) >= 252 else np.nan
        feats["pre_earn_drift_10d"] = feats["ret_10d"]
        feats["pre_earn_drift_5d"]  = feats["ret_5d"]

        for w, label in [(5,"ma5"),(10,"ma10"),(20,"ma20"),(50,"ma50"),(200,"ma200")]:
            ma = close.iloc[-w:].mean() if len(close) >= w else np.nan
            feats[f"price_to_{label}"] = price / ma if (ma and ma > 0) else np.nan

        daily_rets = close.pct_change().dropna()
        feats["vol_5d"]          = daily_rets.iloc[-5:].std()  * np.sqrt(252) if len(daily_rets) >= 5  else np.nan
        feats["vol_10d"]         = daily_rets.iloc[-10:].std() * np.sqrt(252) if len(daily_rets) >= 10 else np.nan
        feats["vol_20d"]         = daily_rets.iloc[-20:].std() * np.sqrt(252) if len(daily_rets) >= 20 else np.nan
        feats["vol_60d"]         = daily_rets.iloc[-60:].std() * np.sqrt(252) if len(daily_rets) >= 60 else np.nan
        feats["avg_abs_ret_60d"] = daily_rets.iloc[-60:].abs().mean()          if len(daily_rets) >= 60 else np.nan
        feats["avg_abs_ret_20d"] = daily_rets.iloc[-20:].abs().mean()          if len(daily_rets) >= 20 else np.nan

        if "High" in hist.columns and "Low" in hist.columns:
            atr = (hist["High"] - hist["Low"]).iloc[-14:].mean()
            feats["atr_pct"] = atr / price if price > 0 else np.nan
        else:
            feats["atr_pct"] = np.nan

        delta = close.diff()
        gain  = delta.where(delta > 0, 0).rolling(14).mean()
        loss  = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs    = gain / loss.replace(0, np.nan)
        feats["rsi"] = (100 - 100 / (1 + rs)).iloc[-1]

        high_52w = close.iloc[-252:].max() if len(close) >= 252 else close.max()
        low_52w  = close.iloc[-252:].min() if len(close) >= 252 else close.min()
        rng = high_52w - low_52w
        feats["price_in_52w_range"] = (price - low_52w) / rng if rng > 0 else 0.5

        vol_ma5  = volume.iloc[-5:].mean()  if len(volume) >= 5  else np.nan
        vol_ma20 = volume.iloc[-20:].mean() if len(volume) >= 20 else np.nan
        feats["volume_ratio"]    = volume.iloc[-1] / vol_ma5  if (vol_ma5  and vol_ma5  > 0) else np.nan
        feats["volume_ratio_20"] = volume.iloc[-1] / vol_ma20 if (vol_ma20 and vol_ma20 > 0) else np.nan

        feats["earn_month"]     = pd.Timestamp(as_of_date).month
        feats["earn_month_sin"] = np.sin(2 * np.pi * pd.Timestamp(as_of_date).month / 12)
        feats["earn_month_cos"] = np.cos(2 * np.pi * pd.Timestamp(as_of_date).month / 12)
        feats["earn_quarter"]   = (pd.Timestamp(as_of_date).month - 1) // 3 + 1

    except Exception:
        pass
    return feats


def compute_training_features(symbol: str, as_of_date, price_df: pd.DataFrame) -> Dict:
    """
    Technical features computed EXACTLY the way earnings_predictor.py computed
    them for training (copied from its compute_technical_features). The model
    only gives sensible scores when live inputs use the same formulas, e.g.
    vol_Nd is DAILY std here, not annualized.
    """
    feats: Dict = {}
    try:
        as_of = pd.Timestamp(as_of_date)
        hist  = price_df[price_df.index < as_of].copy()
        if len(hist) < 60:
            return feats

        close  = hist["Close"]
        volume = hist["Volume"]
        high   = hist["High"]
        low    = hist["Low"]
        ret    = close.pct_change()

        # Trend / momentum
        for w in [5, 10, 20, 50, 200]:
            if len(close) >= w:
                feats[f"ma{w}"]          = close.rolling(w).mean().iloc[-1]
                feats[f"price_to_ma{w}"] = close.iloc[-1] / feats[f"ma{w}"]
                feats[f"ret_{w}d"]       = (close.iloc[-1] / close.iloc[-w] - 1)

        # Volatility (daily, not annualized)
        for w in [5, 10, 20, 60]:
            if len(ret) >= w:
                feats[f"vol_{w}d"] = ret.rolling(w).std().iloc[-1]

        # Volume
        v20 = volume.rolling(20).mean().iloc[-1]
        feats["vol_ratio_5_20"] = volume.rolling(5).mean().iloc[-1] / v20 if v20 > 0 else 1
        feats["vol_ratio_1_20"] = volume.iloc[-1] / v20 if v20 > 0 else 1

        # RSI
        delta = close.diff()
        gain  = delta.where(delta > 0, 0).rolling(14).mean()
        loss  = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs    = gain / loss.replace(0, np.nan)
        rsi   = 100 - (100 / (1 + rs))
        feats["rsi"]        = rsi.iloc[-1]
        feats["rsi_7d_chg"] = rsi.iloc[-1] - rsi.iloc[-8] if len(rsi) > 8 else np.nan

        # MACD
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd  = ema12 - ema26
        sig   = macd.ewm(span=9, adjust=False).mean()
        feats["macd_hist"]     = (macd - sig).iloc[-1]
        feats["macd_hist_chg"] = (macd - sig).diff().iloc[-1]

        # Bollinger %B
        bb_mid = close.rolling(20).mean()
        bb_std = close.rolling(20).std()
        feats["bb_pct"] = (
            (close.iloc[-1] - (bb_mid - 2 * bb_std).iloc[-1]) / (4 * bb_std.iloc[-1])
            if bb_std.iloc[-1] > 0 else 0.5
        )

        # ATR (true range)
        if len(hist) >= 15:
            prev_close = close.shift(1)
            tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()],
                           axis=1).max(axis=1)
            feats["atr_14"]  = tr.rolling(14).mean().iloc[-1]
            feats["atr_pct"] = feats["atr_14"] / close.iloc[-1]

        # Pre-earnings drift
        for d in [5, 10, 20]:
            if len(close) >= d:
                feats[f"pre_earn_drift_{d}d"] = close.iloc[-1] / close.iloc[-d] - 1

        feats["avg_abs_ret_60d"] = ret.iloc[-60:].abs().mean() if len(ret) >= 60 else np.nan

        # 52-week range (needs a full year, same as training)
        if len(close) >= 252:
            hi52 = close.rolling(252).max().iloc[-1]
            lo52 = close.rolling(252).min().iloc[-1]
            rng  = hi52 - lo52
            feats["price_in_52w_range"] = (close.iloc[-1] - lo52) / rng if rng > 0 else 0.5
    except Exception:
        pass
    return feats


def get_av_features(symbol: str) -> Dict:
    """Alpha Vantage EPS beat rate + guidance features."""
    feats = {
        "av_eps_surprise_pct": np.nan, "av_eps_beat_streak": 0,
        "av_eps_beat_rate": np.nan, "av_has_data": 0,
        "av_guidance_trend": np.nan, "av_estimate_revision_recent": np.nan,
        "av_surprise_volatility": np.nan,
    }
    try:
        url  = (f"https://www.alphavantage.co/query"
                f"?function=EARNINGS&symbol={symbol}&apikey={ALPHA_VANTAGE_KEY}")
        resp = requests.get(url, timeout=10)
        data = resp.json()
        quarterly = data.get("quarterlyEarnings", [])
        if not quarterly:
            return feats
        feats["av_has_data"] = 1
        surprises, beats, estimates = [], [], []
        for q in quarterly[:8]:
            try:
                surp = float(q.get("surprisePercentage", "nan"))
                est  = float(q.get("estimatedEPS", "nan"))
                if not np.isnan(surp):
                    surprises.append(surp)
                    beats.append(1 if surp > 0 else 0)
                if not np.isnan(est):
                    estimates.append(est)
            except Exception:
                continue
        if surprises:
            feats["av_eps_surprise_pct"] = float(surprises[0])
            feats["av_eps_beat_rate"]    = float(np.mean(beats))
            streak = 0
            for b in beats:
                if b == 1: streak += 1
                else: break
            feats["av_eps_beat_streak"] = streak
            if len(surprises) >= 3:
                feats["av_surprise_volatility"] = float(np.std(surprises[:4]))
        if len(estimates) >= 3:
            feats["av_guidance_trend"] = float(estimates[0] - estimates[2])
        if len(estimates) >= 2:
            feats["av_estimate_revision_recent"] = float(estimates[0] - estimates[1])
    except Exception:
        pass
    time.sleep(0.15)
    return feats


def get_news_sentiment(symbol: str, as_of_date) -> Dict:
    """News sentiment features."""
    feats = {"news_sentiment_mean": 0.0, "news_sentiment_std": 0.0,
             "news_positive_ratio": 0.0, "news_count": 0}
    if not TEXTBLOB_AVAILABLE:
        return feats
    try:
        ticker   = yf.Ticker(symbol)
        news     = ticker.news
        if not news:
            return feats
        as_of_ts = pd.Timestamp(as_of_date).timestamp()
        cutoff   = as_of_ts - 14 * 86400
        scores   = []
        for item in news:
            content  = item.get("content", item)
            pub_time = item.get("providerPublishTime")
            if pub_time is None:
                pub_str = content.get("pubDate") or content.get("displayTime")
                if pub_str:
                    try:
                        pub_time = pd.Timestamp(pub_str).timestamp()
                    except Exception:
                        pub_time = None
            if pub_time is None or pub_time < cutoff or pub_time > as_of_ts:
                continue
            headline = content.get("title", "") or item.get("title", "")
            summary  = content.get("summary", "") or item.get("summary", "")
            blob     = TextBlob(f"{headline}. {summary}")
            scores.append(blob.sentiment.polarity)
        if scores:
            feats["news_sentiment_mean"] = float(np.mean(scores))
            feats["news_sentiment_std"]  = float(np.std(scores))
            feats["news_positive_ratio"] = float(sum(1 for s in scores if s > 0) / len(scores))
            feats["news_count"]          = len(scores)
    except Exception:
        pass
    return feats


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — SCORING
# ══════════════════════════════════════════════════════════════════════════════

def score_upcoming(pipeline, features: List[str], upcoming: pd.DataFrame,
                   report: Dict) -> pd.DataFrame:
    """Score all upcoming earnings events."""
    print(f"\n[SCORING] Scoring {len(upcoming)} upcoming earnings events...")

    sector_stats      = report.get("sector_stats", {})
    sector_categories = report.get("sector_categories", [])
    threshold         = report.get("optimal_threshold", 0.5)
    uses_av   = any(f.startswith("av_") for f in features)
    uses_news = any(f.startswith("news_") for f in features)

    results = []
    for i, (_, row) in enumerate(upcoming.iterrows()):
        symbol       = row["symbol"]
        earnings_date = row["earnings_date"]
        days_until   = row.get("days_until", "?")

        if (i + 1) % 10 == 0:
            print(f"  Scoring {i+1}/{len(upcoming)}...")

        try:
            ticker   = yf.Ticker(symbol)

            # Market cap filter
            try:
                mkt_cap = getattr(ticker.fast_info, "market_cap", 0) or 0
            except Exception:
                mkt_cap = 0
            if mkt_cap < MIN_MARKET_CAP:
                cap_str = f"${mkt_cap/1e6:.0f}M" if mkt_cap > 0 else "unknown"
                print(f"    → {symbol} skipped (market cap {cap_str} < ${MIN_MARKET_CAP/1e6:.0f}M)")
                continue

            # Price history
            price_df = ticker.history(period="2y", auto_adjust=True)
            price_df.index = pd.to_datetime(price_df.index).tz_localize(None)
            if price_df.empty or len(price_df) < 30:
                continue

            # Date verification
            date_flag = ""
            try:
                yf_cal = ticker.calendar
                if isinstance(yf_cal, dict) and "Earnings Date" in yf_cal:
                    yf_dates = yf_cal["Earnings Date"]
                    if not isinstance(yf_dates, list):
                        yf_dates = [yf_dates]
                    yf_dates = [pd.Timestamp(d) for d in yf_dates if d is not None]
                    if yf_dates:
                        primary = pd.Timestamp(earnings_date)
                        closest = min(yf_dates, key=lambda d: abs((d - primary).days))
                        delta   = abs((closest - primary).days)
                        if delta > 7:
                            date_flag = f"⚠ DATE MISMATCH: calendar={earnings_date}, yfinance={closest.date()} ({delta}d apart)"
                            print(f"    → {symbol}: {date_flag}")
            except Exception:
                pass

            # Build features as of the earnings date: training used every bar
            # strictly before the earnings date, so the live cutoff matches it.
            as_of = pd.Timestamp(earnings_date)
            feats = compute_technical_features(symbol, as_of, price_df)
            feats.update(compute_training_features(symbol, as_of, price_df))  # training formulas win
            # has_estimate was 0 for every training row, so it's held at 0 live too
            feats["has_estimate"] = 0
            if uses_av:
                feats.update(get_av_features(symbol))
            if uses_news:
                feats.update(get_news_sentiment(symbol, datetime.today()))

            # Sector features
            try:
                sector = ticker.info.get("sector", "Unknown") or "Unknown"
            except Exception:
                sector = "Unknown"
            feats["sector_code"] = (
                sector_categories.index(sector) if sector in sector_categories else -1
            )
            for col in ["vol_60d", "atr_pct", "avg_abs_ret_60d"]:
                stat = sector_stats.get(sector, {}).get(col)
                if stat and stat.get("std", 0) not in (0, None) and col in feats:
                    feats[f"{col}_sector_z"] = (feats[col] - stat["mean"]) / stat["std"]
                else:
                    feats[f"{col}_sector_z"] = 0.0

            # Align to training features
            feat_df = pd.DataFrame([feats])
            for f in features:
                if f not in feat_df.columns:
                    feat_df[f] = np.nan
            feat_df = feat_df[features]
            feat_df = feat_df.apply(pd.to_numeric, errors="coerce")

            # ── Data quality check ────────────────────────────────────────────
            # Count how many training features are NaN before filling.
            # When too many are missing the model falls back to median values
            # for fundamental signals (AV EPS, analyst revisions, options data)
            # which can generate false positives — the stock looks "average"
            # when it may actually have negative fundamental signals.
            n_features    = len(features)
            n_nan         = feat_df.isnull().sum().sum()
            nan_pct       = n_nan / n_features * 100
            DATA_FLAG_THRESHOLD = 30  # flag if >30% of features are missing
            data_flag = ""
            if nan_pct > DATA_FLAG_THRESHOLD:
                data_flag = f"⚠ LIMITED DATA: {nan_pct:.0f}% of features missing (score may be unreliable)"
                print(f"    → {symbol}: {data_flag}")

            # Missing values go to the model's own median imputer, exactly as in
            # training. (Filling with 0 here used to feed the model fake values.)
            feat_df = feat_df.replace([np.inf, -np.inf], np.nan)

            prob         = pipeline.predict_proba(feat_df)[0][1]
            current_price = price_df["Close"].iloc[-1]
            rsi_val      = feats.get("rsi", 50)
            sentiment    = feats.get("news_sentiment_mean", 0.0)
            drift_10d    = feats.get("pre_earn_drift_10d", np.nan)

            results.append({
                "Symbol":             symbol,
                "Earnings Date":      earnings_date,
                "Days Until":         days_until,
                "Positive Prob":      round(prob, 3),
                "Market Cap ($B)":    round(mkt_cap / 1e9, 2) if mkt_cap > 0 else "?",
                "News Sentiment":     round(sentiment, 3) if uses_news else "",
                "Pre-earn Drift 10d": round(drift_10d * 100, 1) if pd.notna(drift_10d) else "?",
                "RSI":                round(rsi_val, 1) if pd.notna(rsi_val) else "?",
                "Signal":             "✓ BUY" if prob >= threshold else "–",
                "Date Flag":          date_flag,
                "Data Flag":          data_flag,
            })

            time.sleep(0.1)

        except Exception as e:
            print(f"    → {symbol} error: {e}")
            continue

    if not results:
        return pd.DataFrame()

    return pd.DataFrame(results).sort_values("Positive Prob", ascending=False)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — DISPLAY
# ══════════════════════════════════════════════════════════════════════════════

def display_results(predictions: pd.DataFrame, report: Dict):
    threshold  = report.get("optimal_threshold", 0.5)
    buy_signals = predictions[predictions["Positive Prob"] >= threshold].copy()

    using_fallback = False
    if buy_signals.empty and not predictions.empty:
        fallback_thresh = predictions["Positive Prob"].quantile(0.70)
        buy_signals     = predictions[predictions["Positive Prob"] >= fallback_thresh].head(10)
        using_fallback  = True

    display_cols = ["Symbol", "Earnings Date", "Days Until", "Positive Prob",
                    "Market Cap ($B)", "News Sentiment", "Pre-earn Drift 10d", "RSI", "Signal", "Data Flag"]
    display_cols = [c for c in display_cols if c in buy_signals.columns]

    print(f"\n{'='*70}")
    if using_fallback:
        print(f" UPCOMING EARNINGS — TOP RANKED (off-season fallback)")
        print(f" (threshold {threshold:.2f} found no hits — showing top 10 of {len(predictions)})")
    else:
        print(f" UPCOMING EARNINGS — POSITIVE REACTION PREDICTED")
        print(f" (threshold: {threshold:.2f} | {len(buy_signals)} of {len(predictions)} screened | ≥${MIN_MARKET_CAP/1e6:.0f}M cap)")
    print(f"{'='*70}")

    if buy_signals.empty:
        print("  No signals. Try --days-ahead 60 to widen the window.")
    else:
        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", 120)
        print(buy_signals[display_cols].to_string(index=False))

    # Date mismatch warnings
    if "Date Flag" in buy_signals.columns:
        flagged = buy_signals[buy_signals["Date Flag"] != ""]
        if not flagged.empty:
            print(f"\n{'='*70}")
            print(f" ⚠  DATE MISMATCH WARNINGS — verify before trading")
            print(f"{'='*70}")
            for _, r in flagged.iterrows():
                print(f"  {r['Symbol']:8s}  {r['Date Flag']}")

    # Data quality warnings
    if "Data Flag" in buy_signals.columns:
        flagged_data = buy_signals[buy_signals["Data Flag"] != ""]
        if not flagged_data.empty:
            print(f"\n{'='*70}")
            print(f" ⚠  LIMITED DATA WARNINGS — score may be unreliable")
            print(f"    Missing data causes model to use median values for")
            print(f"    fundamental signals — potential false positive risk")
            print(f"{'='*70}")
            for _, r in flagged_data.iterrows():
                print(f"  {r['Symbol']:8s}  {r['Data Flag']}")

    print(f"{'='*70}")

    # Save
    predictions.to_csv("earnings_all.csv", index=False)
    if not buy_signals.empty:
        buy_signals.to_csv("earnings_buy_signals.csv", index=False)
        print(f"\n[SAVE] Buy signals → earnings_buy_signals.csv ({len(buy_signals)} stocks)")
    print(f"[SAVE] Full scan   → earnings_all.csv ({len(predictions)} stocks)")

    # Model stats
    cv_auc = report.get("cv_roc_auc_mean", "N/A")
    t_auc  = report.get("test_roc_auc", "N/A")
    print(f"\n  Model: CV AUC={cv_auc:.3f}  Test AUC={t_auc:.3f}" if isinstance(cv_auc, float) else "")
    print(f"\nRemember: all investing involves risk. Past accuracy ≠ future results.\n")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — MAIN
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Earnings Predictor — live runner (load model + score upcoming earnings)."
    )
    p.add_argument("--model-path",      default=DEFAULT_MODEL_PATH,
                   help=f"Path to earnings_model.pkl (default: {DEFAULT_MODEL_PATH})")
    p.add_argument("--days-ahead",      type=int, default=14,
                   help="How many days ahead to scan for earnings (default: 14)")
    p.add_argument("--non-interactive", action="store_true",
                   help="Never prompt — use all defaults")
    args, _ = p.parse_known_args()
    return args


def main():
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║           EARNINGS PREDICTOR — LIVE RUNNER                                  ║
╚══════════════════════════════════════════════════════════════════════════════╝
""")
    args = parse_args()

    # Load model — always, no training option
    pipeline, features, report = load_model(args.model_path)

    # Days ahead
    if args.non_interactive:
        days_ahead = args.days_ahead
    else:
        try:
            raw = input(f"\nHow many days ahead to scan for earnings? (default {args.days_ahead}): ").strip()
            days_ahead = int(raw) if raw else args.days_ahead
        except Exception:
            days_ahead = args.days_ahead

    # Get universe and calendar
    symbols  = get_all_symbols()
    upcoming = get_upcoming_earnings_calendar(symbols, days_ahead=days_ahead)

    if upcoming.empty:
        print(f"[INFO] No earnings found in next {days_ahead} days.")
        print(f"       Try running with --days-ahead 30 or larger.")
        return

    # Score
    predictions = score_upcoming(pipeline, features, upcoming, report)

    if predictions.empty:
        print("[ERROR] No stocks passed scoring. Check API access.")
        return

    # Display
    display_results(predictions, report)


if __name__ == "__main__":
    main()
