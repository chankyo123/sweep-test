from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

try:
    import google.generativeai as genai
except Exception:
    genai = None


MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December"
)


# -----------------------------
# Config
# -----------------------------
@dataclass
class StrategyConfig:
    version: str = "V28.6"
    strategy_name: str = "V28 Beast & Hibernation (Debuggable + Sweep-ready + LLM optional)"

    base_asset: str = "SPY"
    high_beta: Tuple[str, ...] = ("NVDA", "COIN", "MSTR", "HOOD", "NFLX", "SHOP")
    defensive: Tuple[str, ...] = ("JPM", "RTX", "XOM", "LLY")

    commission_rate: float = 0.002
    initial_cash: float = 100.0

    # default evaluation years
    years: Tuple[int, ...] = (2022, 2023, 2024)

    # Signals
    rsi_period: int = 14
    oversold_rsi: float = 40.0
    cooldown_days: int = 5
    confirm_rebound: bool = True  # require Close > SMA5

    # Market regime (base)
    regime_sma_days: int = 200
    regime_confirm_days: int = 3  # hysteresis: require N consecutive days to switch

    # Optional: base “risk-on” filter even inside BULL regime (off by default to preserve your current best)
    base_mom_filter: bool = False
    base_mom_sma_days: int = 50
    base_mom_return_days: int = 20
    base_mom_confirm_days: int = 0  # 0 = no confirm, else require N consecutive days to switch risk_on/off

    # Bear asset (CASH or short T-bill ETF like BIL/SGOV)
    bear_asset: str = "BIL"

    # Satellite trend filter (optional)
    sat_trend_sma_days: int = 200
    use_sat_trend_filter: bool = True

    # Risk / exits
    max_hold_days: int = 10
    rsi_exit: float = 70.0

    # ATR exits
    atr_period: int = 14
    atr_mult_sl: float = 2.0
    atr_mult_tp: float = 3.0
    atr_mult_trail: float = 2.5

    # Downloads
    download_start: str = "2021-06-01"
    download_end: str = "2025-01-31"

    # News (only needed if LLM enabled)
    wiki_portal_base: str = "https://en.wikipedia.org/wiki/Portal:Current_events"
    news_lookback_days: int = 3
    max_headlines: int = 18
    use_keyword_filter: bool = False
    keywords: Tuple[str, ...] = (
        "economy", "market", "fed", "rate", "inflation",
        "ai", "nvidia", "crypto", "bitcoin",
        "war", "defense", "oil", "recession",
    )

    # LLM
    model_name: str = "gemini-2.5-flash"
    llm_temperature: float = 0.0
    llm_sleep_sec: float = 0.4

    # Cache
    cache_file: str = "sentiment_cache.json"
    prompt_version: str = "v28_6_json"

    # Base behavior
    cash_reserve: float = 0.20          # limits how much you deploy into base (SPY/BIL)
    enable_base_topup: bool = False

    # Satellites cash buffer (separate from cash_reserve)
    sat_cash_buffer: float = 0.0


# -----------------------------
# Indicators
# -----------------------------
def calculate_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["High"]
    low = df["Low"]
    close = df["Close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1
    ).max(axis=1)
    return tr.rolling(window=period).mean()


def realized_vol(close: pd.Series, window: int = 20) -> pd.Series:
    ret = close.pct_change()
    return ret.rolling(window=window).std() * np.sqrt(252)


def rolling_return(close: pd.Series, days: int) -> pd.Series:
    return close.pct_change(periods=days)


# -----------------------------
# Cache
# -----------------------------
def load_cache(path: str) -> Dict[str, dict]:
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_cache(path: str, cache: Dict[str, dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


# -----------------------------
# News scraping (Wikipedia portal)
# -----------------------------
def _clean_bullet(text: str) -> str:
    return " ".join(text.split()).strip()


def get_monthly_news(cfg: StrategyConfig, year: int, month_name: str) -> Dict[str, List[str]]:
    url = f"{cfg.wiki_portal_base}/{month_name}_{year}"
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        response = requests.get(url, headers=headers, timeout=20)
        response.raise_for_status()
    except Exception:
        return {}

    soup = BeautifulSoup(response.content, "html.parser")
    daily_news: Dict[str, List[str]] = {}

    for day in soup.find_all("div", class_="vevent"):
        date_id = day.get("id")
        if not date_id:
            continue
        try:
            dt = datetime.strptime(date_id, "%Y_%B_%d")
        except Exception:
            continue

        date_str = dt.strftime("%Y-%m-%d")
        bullets: List[str] = []
        for li in day.find_all("li"):
            txt = _clean_bullet(li.get_text())
            if len(txt) < 30:
                continue
            if cfg.use_keyword_filter:
                low = txt.lower()
                if not any(k in low for k in cfg.keywords):
                    continue
            bullets.append(txt)

        bullets = bullets[: cfg.max_headlines]
        if bullets:
            daily_news[date_str] = bullets

    return daily_news


def build_news_map(cfg: StrategyConfig) -> Dict[str, List[str]]:
    news_map: Dict[str, List[str]] = {}
    for year in cfg.years:
        for month in MONTHS:
            m = get_monthly_news(cfg, year, month)
            for d, items in m.items():
                if d not in news_map:
                    news_map[d] = items
                else:
                    merged = list(dict.fromkeys(news_map[d] + items))
                    news_map[d] = merged[: cfg.max_headlines]
    return news_map


def gather_news_with_lookback(cfg: StrategyConfig, news_map: Dict[str, List[str]], trade_day: pd.Timestamp) -> List[str]:
    out: List[str] = []
    for k in range(1, cfg.news_lookback_days + 1):
        d = (trade_day.to_pydatetime().date() - timedelta(days=k)).strftime("%Y-%m-%d")
        if d in news_map:
            out.extend(news_map[d])
    return list(dict.fromkeys(out))[: cfg.max_headlines]


# -----------------------------
# LLM wrapper (optional)
# -----------------------------
class LLMNewsFilter:
    def __init__(self, cfg: StrategyConfig, enabled: bool, api_key: Optional[str]):
        self.cfg = cfg
        self.cache_file = cfg.cache_file
        self.cache = load_cache(cfg.cache_file)
        self.enabled = bool(enabled) and bool(api_key) and (genai is not None)
        self.model = None
        if self.enabled:
            genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel(cfg.model_name)

    def analyze(self, lookback_end_date: str, headlines: List[str], ticker: str, regime: str, is_defensive: bool) -> dict:
        cache_key = f"{self.cfg.prompt_version}|{lookback_end_date}|{ticker}|{regime}"
        if cache_key in self.cache:
            return self.cache[cache_key]

        if not self.enabled or self.model is None:
            res = {"decision": "IGNORE", "confidence": 0.0, "reason": "LLM disabled."}
            self.cache[cache_key] = res
            save_cache(self.cache_file, self.cache)
            return res

        headlines_text = "(No headlines found.)" if not headlines else "\n".join([f"- {h}" for h in headlines])
        prompt = f"""
You are a risk-averse systematic trader.

Context:
- Ticker: {ticker}
- Setup: OVERSOLD + early rebound
- Market regime: {regime}
- Defensive ticker: {str(is_defensive)}

Headlines:
{headlines_text}

Return JSON ONLY:
{{"decision":"BUY_DIP" or "IGNORE","confidence":0.0 to 1.0,"reason":"one concise sentence"}}
""".strip()

        try:
            try:
                resp = self.model.generate_content(
                    prompt,
                    generation_config={
                        "response_mime_type": "application/json",
                        "temperature": float(self.cfg.llm_temperature),
                    },
                )
                text = resp.text
            except Exception:
                resp = self.model.generate_content(prompt)
                text = getattr(resp, "text", "")

            parsed = json.loads(text)
            d = parsed.get("decision")
            c = parsed.get("confidence", 0.0)
            r = parsed.get("reason", "")

            if d not in ("BUY_DIP", "IGNORE"):
                res = {"decision": "IGNORE", "confidence": 0.0, "reason": "Invalid LLM schema."}
            else:
                try:
                    c = float(c)
                except Exception:
                    c = 0.0
                c = max(0.0, min(1.0, c))
                r = r.strip() if isinstance(r, str) and r.strip() else "No reason provided."
                res = {"decision": d, "confidence": c, "reason": r}

            self.cache[cache_key] = res
            save_cache(self.cache_file, self.cache)
            time.sleep(self.cfg.llm_sleep_sec)
            return res
        except Exception:
            res = {"decision": "IGNORE", "confidence": 0.0, "reason": "LLM request failed."}
            self.cache[cache_key] = res
            save_cache(self.cache_file, self.cache)
            return res


# -----------------------------
# Market data
# -----------------------------
def download_market_data(tickers: List[str], cfg: StrategyConfig) -> Dict[str, pd.DataFrame]:
    print("📉 Downloading market data...")
    data = yf.download(
        tickers,
        start=cfg.download_start,
        end=cfg.download_end,
        progress=False,
        group_by="ticker",
        auto_adjust=True,
        threads=True,
    )

    out: Dict[str, pd.DataFrame] = {}
    for t in tickers:
        try:
            df = data.copy() if len(tickers) == 1 else data[t].copy()
            df.index = pd.to_datetime(df.index).tz_localize(None)

            df["RSI"] = calculate_rsi(df["Close"], cfg.rsi_period)
            df["Prev_RSI"] = df["RSI"].shift(1)
            df["Vol20"] = realized_vol(df["Close"], 20)
            df["ATR"] = calculate_atr(df, cfg.atr_period)
            df["SMA_5"] = df["Close"].rolling(window=5).mean()
            df["Ret_base_mom"] = rolling_return(df["Close"], cfg.base_mom_return_days)

            # sat trend sma
            df[f"SMA_{cfg.sat_trend_sma_days}"] = df["Close"].rolling(window=cfg.sat_trend_sma_days).mean()

            # base regime sma + base mom sma
            if t == cfg.base_asset:
                df[f"SMA_{cfg.regime_sma_days}"] = df["Close"].rolling(window=cfg.regime_sma_days).mean()
                df[f"SMA_{cfg.base_mom_sma_days}"] = df["Close"].rolling(window=cfg.base_mom_sma_days).mean()

            out[t] = df
        except Exception:
            continue

    print("✅ Done.\n")
    return out


def prepare_calendar(spy_df: pd.DataFrame, years: Tuple[int, ...]) -> pd.DatetimeIndex:
    cal = spy_df.index
    start = pd.to_datetime(f"{years[0]}-01-01")
    end = pd.to_datetime(f"{years[-1]}-12-31")
    cal = cal[(cal >= start) & (cal <= end)]
    return cal


# -----------------------------
# Portfolio
# -----------------------------
@dataclass
class Position:
    ticker: str
    shares: float
    entry_price: float
    entry_day: pd.Timestamp
    entry_atr: float
    peak_close: float = 0.0


@dataclass
class Portfolio:
    cash: float
    positions: Dict[str, Position] = field(default_factory=dict)
    trade_log: List[dict] = field(default_factory=list)
    daily_history: List[dict] = field(default_factory=list)

    def value(self, market: Dict[str, pd.DataFrame], day: pd.Timestamp, price_col: str = "Close") -> float:
        total = float(self.cash)
        for t, pos in self.positions.items():
            df = market.get(t)
            if df is None:
                continue
            row = df[df.index <= day]
            if row.empty:
                continue
            px = float(row.iloc[-1][price_col])
            total += pos.shares * px
        return float(total)

    def notional(self, market: Dict[str, pd.DataFrame], day: pd.Timestamp, ticker: str, price_col: str = "Close") -> float:
        if ticker not in self.positions:
            return 0.0
        df = market.get(ticker)
        if df is None:
            return 0.0
        row = df[df.index <= day]
        if row.empty:
            return 0.0
        px = float(row.iloc[-1][price_col])
        return float(self.positions[ticker].shares * px)

    def positions_notional_ex_base(self, market: Dict[str, pd.DataFrame], day: pd.Timestamp, base_set: set) -> float:
        tot = 0.0
        for t in self.positions:
            if t in base_set:
                continue
            tot += self.notional(market, day, t, "Close")
        return float(tot)


def apply_commission(notional: float, commission_rate: float) -> float:
    return notional * (1.0 - commission_rate)


def sell_position(p: Portfolio, market: Dict[str, pd.DataFrame], ticker: str, day: pd.Timestamp, commission: float, reason: str) -> None:
    if ticker not in p.positions:
        return
    df = market.get(ticker)
    if df is None or day not in df.index:
        return
    pos = p.positions[ticker]
    px = float(df.loc[day]["Open"])
    proceeds = apply_commission(pos.shares * px, commission)
    pnl = proceeds - (pos.shares * pos.entry_price)
    p.cash += proceeds
    p.trade_log.append({"Date": str(day.date()), "Ticker": ticker, "Action": "SELL", "PnL": pnl, "Reason": reason})
    del p.positions[ticker]


def buy_position(p: Portfolio, market: Dict[str, pd.DataFrame], ticker: str, day: pd.Timestamp, commission: float, dollar_amount: float, reason: str) -> None:
    if dollar_amount <= 0:
        return
    if dollar_amount > p.cash:
        dollar_amount = p.cash
    if dollar_amount <= 0:
        return

    df = market.get(ticker)
    if df is None or day not in df.index:
        return

    px = float(df.loc[day]["Open"])
    spend_after_fee = apply_commission(dollar_amount, commission)
    shares = spend_after_fee / px if px > 0 else 0.0
    if shares <= 0:
        return

    prev = df[df.index < day]
    atr = float(prev.iloc[-1]["ATR"]) if not prev.empty else 0.0
    if np.isnan(atr):
        atr = 0.0

    p.cash -= dollar_amount

    if ticker in p.positions:
        old = p.positions[ticker]
        new_shares = old.shares + shares
        new_entry = (old.entry_price * old.shares + px * shares) / max(1e-12, new_shares)
        old.shares = new_shares
        old.entry_price = new_entry
        old.entry_day = min(old.entry_day, day)
        old.entry_atr = max(old.entry_atr, atr)
        old.peak_close = max(old.peak_close, px)
    else:
        p.positions[ticker] = Position(ticker=ticker, shares=shares, entry_price=px, entry_day=day, entry_atr=atr, peak_close=px)

    p.trade_log.append({"Date": str(day.date()), "Ticker": ticker, "Action": "BUY", "PnL": 0.0, "Reason": reason})


def ensure_cash_from_base(p: Portfolio, market: Dict[str, pd.DataFrame], base: str, day: pd.Timestamp, commission: float, needed_cash: float) -> None:
    if needed_cash <= 0 or p.cash >= needed_cash:
        return
    if base not in p.positions:
        return

    df = market.get(base)
    if df is None or day not in df.index:
        return

    pos = p.positions[base]
    px = float(df.loc[day]["Open"])
    if px <= 0:
        return

    gross_needed = (needed_cash - p.cash) / max(1e-12, (1.0 - commission))
    shares_to_sell = min(pos.shares, gross_needed / px)
    if shares_to_sell <= 0:
        return

    proceeds = apply_commission(shares_to_sell * px, commission)
    pnl = proceeds - (shares_to_sell * pos.entry_price)

    p.cash += proceeds
    pos.shares -= shares_to_sell
    p.trade_log.append({"Date": str(day.date()), "Ticker": base, "Action": "SELL", "PnL": pnl, "Reason": "FUND_SATELLITES"})
    if pos.shares <= 1e-12:
        del p.positions[base]


# -----------------------------
# Metrics
# -----------------------------
def compute_metrics_from_equity(equity_df: pd.DataFrame) -> dict:
    if equity_df.empty:
        return {"total_return": 0.0, "sharpe": 0.0, "mdd": 0.0}
    df = equity_df.copy()
    df["Return"] = df["Equity"].pct_change().fillna(0.0)
    total_return = df["Equity"].iloc[-1] / df["Equity"].iloc[0] - 1.0
    mean_ret = df["Return"].mean()
    std_ret = df["Return"].std()
    sharpe = 0.0 if std_ret == 0 else (mean_ret / std_ret) * np.sqrt(252)
    df["Peak"] = df["Equity"].cummax()
    df["Drawdown"] = (df["Equity"] - df["Peak"]) / df["Peak"]
    mdd = float(df["Drawdown"].min())
    return {"total_return": float(total_return), "sharpe": float(sharpe), "mdd": float(mdd)}


def slice_years(df: pd.DataFrame, years: List[int]) -> pd.DataFrame:
    if df.empty:
        return df
    d = df.copy()
    d["Year"] = pd.to_datetime(d["Date"]).dt.year
    return d[d["Year"].isin(years)].drop(columns=["Year"])


# -----------------------------
# Strategy logic
# -----------------------------
def oversold_rebound(df: pd.DataFrame, asof_day: pd.Timestamp, cfg: StrategyConfig) -> Tuple[bool, float]:
    hist = df[df.index <= asof_day]
    if hist.empty:
        return False, float("nan")

    rsi = float(hist.iloc[-1]["RSI"])
    prev = float(hist.iloc[-1]["Prev_RSI"])
    if np.isnan(rsi) or np.isnan(prev):
        return False, rsi

    cond = (rsi < cfg.oversold_rsi) and (rsi > prev)

    if cfg.confirm_rebound:
        close = float(hist.iloc[-1]["Close"])
        sma5 = float(hist.iloc[-1]["SMA_5"])
        if np.isnan(sma5):
            return False, rsi
        cond = cond and (close > sma5)

    if cfg.use_sat_trend_filter:
        close = float(hist.iloc[-1]["Close"])
        sma = float(hist.iloc[-1].get(f"SMA_{cfg.sat_trend_sma_days}", np.nan))
        if np.isnan(sma):
            return False, rsi
        cond = cond and (close > sma)

    return bool(cond), rsi


def atr_exit_should_sell(cfg: StrategyConfig, pos: Position, df: pd.DataFrame, day: pd.Timestamp) -> Tuple[bool, str]:
    hist = df[df.index <= day]
    if hist.empty:
        return False, ""
    close = float(hist.iloc[-1]["Close"])
    pos.peak_close = max(pos.peak_close, close)

    atr = float(pos.entry_atr)
    if atr <= 0:
        return False, ""

    stop = pos.entry_price - cfg.atr_mult_sl * atr
    take = pos.entry_price + cfg.atr_mult_tp * atr
    trail = pos.peak_close - cfg.atr_mult_trail * atr

    if close <= stop:
        return True, "ATR_STOP"
    if close >= take:
        return True, "ATR_TAKE"
    if close <= trail and pos.peak_close > pos.entry_price:
        return True, "ATR_TRAIL"
    return False, ""


def size_for_asset(df: pd.DataFrame, asof_day: pd.Timestamp, equity: float, max_pos: float, vol_target: Optional[float]) -> float:
    if equity <= 0:
        return 0.0
    w = float(max_pos)
    if vol_target is not None:
        hist = df[df.index <= asof_day]
        if not hist.empty:
            v = float(hist.iloc[-1]["Vol20"])
            if not np.isnan(v) and v > 1e-6:
                w = min(w, float(vol_target) / v)
    w = max(0.0, min(float(max_pos), w))
    return float(w * equity)


# -----------------------------
# Regime with hysteresis
# -----------------------------
def raw_regime_signal(spy_df: pd.DataFrame, asof_day: pd.Timestamp, sma_days: int) -> Tuple[bool, float, float]:
    hist = spy_df[spy_df.index <= asof_day]
    if hist.empty:
        return True, float("nan"), float("nan")

    row = hist.iloc[-1]
    close = float(row["Close"])
    sma = float(row.get(f"SMA_{sma_days}", np.nan))
    if np.isnan(sma):
        return True, close, sma

    return (close > sma), close, sma


def update_regime_with_confirm(prev_regime: str, raw_bull: bool, bull_streak: int, bear_streak: int, confirm_days: int) -> Tuple[str, int, int, bool]:
    if raw_bull:
        bull_streak += 1
        bear_streak = 0
    else:
        bear_streak += 1
        bull_streak = 0

    new_regime = prev_regime
    switched = False

    if prev_regime == "BEAR" and bull_streak >= confirm_days:
        new_regime = "BULL"
        switched = True
        bull_streak = bear_streak = 0
    elif prev_regime == "BULL" and bear_streak >= confirm_days:
        new_regime = "BEAR"
        switched = True
        bull_streak = bear_streak = 0

    return new_regime, bull_streak, bear_streak, switched


def base_risk_on_signal(cfg: StrategyConfig, spy_df: pd.DataFrame, asof_day: pd.Timestamp) -> Tuple[bool, dict]:
    """
    Returns risk_on bool and diagnostics.
    Uses prev-day close only (asof_day).
    """
    hist = spy_df[spy_df.index <= asof_day]
    if hist.empty:
        return True, {"reason": "no_hist"}

    row = hist.iloc[-1]
    close = float(row["Close"])
    sma200 = float(row.get(f"SMA_{cfg.regime_sma_days}", np.nan))
    sma_m = float(row.get(f"SMA_{cfg.base_mom_sma_days}", np.nan))
    r = float(row.get("Ret_base_mom", np.nan))

    # basic: above SMA200 means "eligible risk-on"
    ok = True
    reasons = []

    if not np.isnan(sma200) and close <= sma200:
        ok = False
        reasons.append("close<=SMA200")

    if cfg.base_mom_filter:
        if not np.isnan(sma_m) and close <= sma_m:
            ok = False
            reasons.append(f"close<=SMA{cfg.base_mom_sma_days}")
        if not np.isnan(r) and r <= 0:
            ok = False
            reasons.append(f"ret{cfg.base_mom_return_days}<=0")

    if not reasons:
        reasons = ["risk_on"]

    return bool(ok), {
        "close": close,
        "sma200": sma200,
        "sma_mom": sma_m,
        "ret_mom": r,
        "reason": ";".join(reasons),
    }


# -----------------------------
# Backtest core (reusable for sweep)
# -----------------------------
def backtest_core(
    cfg: StrategyConfig,
    market: Dict[str, pd.DataFrame],
    years: Tuple[int, ...],
    *,
    ai_mode: str,
    max_pos: float,
    vol_target: Optional[float],
    atr_exits: bool,
    bear_no_high_beta: bool,
    llm_conf_gate: Optional[float],
    topk: int,
    fund_from_base: bool,
    no_ai: bool,
    debug: bool,
    debug_events: bool,
    return_dfs: bool,
) -> dict:
    bear_asset = cfg.bear_asset.strip().upper()
    if bear_asset not in ("CASH", "BIL", "SGOV"):
        raise ValueError("--bear_asset must be one of: CASH, BIL, SGOV")

    if cfg.base_asset not in market or market[cfg.base_asset].empty:
        raise RuntimeError("Base asset data missing.")

    spy_df = market[cfg.base_asset]
    cal = prepare_calendar(spy_df, years)

    targets = list(cfg.high_beta) + list(cfg.defensive)
    bull_base = cfg.base_asset
    bear_base = None if bear_asset == "CASH" else bear_asset
    base_set = set([t for t in [bull_base, bear_base] if t is not None])

    # LLM init
    api_key = None if no_ai else (os.environ.get("GOOGLE_API_KEY", "").strip() or None)
    llm = LLMNewsFilter(cfg, enabled=(not no_ai), api_key=api_key)
    wants_llm = (ai_mode in ("gate", "rank"))
    llm_active = wants_llm and llm.enabled
    if wants_llm and not llm_active:
        ai_mode = "off"
        wants_llm = False
        llm_active = False

    news_map: Dict[str, List[str]] = {}
    if llm_active:
        news_map = build_news_map(cfg)

    p = Portfolio(cash=float(cfg.initial_cash))
    cooldown = 0

    regime = "BULL"
    bull_streak = 0
    bear_streak = 0
    regime_switches: List[dict] = []

    # base mom confirm (optional)
    risk_on = True
    risk_on_streak = 0
    risk_off_streak = 0
    risk_switches: List[dict] = []

    ctr = {
        "days": 0,
        "oversold_hits": 0,
        "buys_satellite": 0,
        "cash_short": 0,
        "cooldown_skips": 0,
        "bear_block_skips": 0,
        "candidates_total": 0,
        "chosen_total": 0,
        "llm_calls": 0,
        "llm_buy": 0,
        "llm_ignore": 0,
        "conf_gate_reject": 0,
        "base_buy": 0,
        "base_sell": 0,
        "bear_buy": 0,
        "bear_sell": 0,
        "regime_switches": 0,
        "riskoff_in_bull_days": 0,
        "risk_switches": 0,
    }

    def log_event(msg: str):
        if debug_events:
            print(msg)

    for i, day in enumerate(cal):
        ctr["days"] += 1
        prev_day = cal[i - 1] if i > 0 else day

        # --- regime update (prev_day close) ---
        raw_bull, spy_close, spy_sma = raw_regime_signal(spy_df, prev_day, cfg.regime_sma_days)
        prev_regime = regime
        regime, bull_streak, bear_streak, switched = update_regime_with_confirm(
            prev_regime, raw_bull, bull_streak, bear_streak, cfg.regime_confirm_days
        )
        if switched:
            ctr["regime_switches"] += 1
            regime_switches.append({
                "day": str(day.date()),
                "from": prev_regime,
                "to": regime,
                "prev_close": None if np.isnan(spy_close) else float(spy_close),
                "prev_sma": None if np.isnan(spy_sma) else float(spy_sma),
                "raw_bull": bool(raw_bull),
            })
            log_event(f"[REGIME] {day.date()} {prev_regime}->{regime} close={spy_close:.2f} sma{cfg.regime_sma_days}={spy_sma:.2f}")

        # --- base risk_on inside BULL (optional) ---
        diag = {}
        if regime == "BULL":
            desired_risk_on, diag = base_risk_on_signal(cfg, spy_df, prev_day)

            if cfg.base_mom_confirm_days and cfg.base_mom_confirm_days > 0:
                if desired_risk_on:
                    risk_on_streak += 1
                    risk_off_streak = 0
                else:
                    risk_off_streak += 1
                    risk_on_streak = 0

                prev_risk_on = risk_on
                if (not risk_on) and (risk_on_streak >= cfg.base_mom_confirm_days):
                    risk_on = True
                    risk_on_streak = risk_off_streak = 0
                elif risk_on and (risk_off_streak >= cfg.base_mom_confirm_days):
                    risk_on = False
                    risk_on_streak = risk_off_streak = 0

                if prev_risk_on != risk_on:
                    ctr["risk_switches"] += 1
                    risk_switches.append({"day": str(day.date()), "from": prev_risk_on, "to": risk_on, "diag": diag})
                    log_event(f"[RISK] {day.date()} risk_on {prev_risk_on}->{risk_on} ({diag.get('reason')})")
            else:
                prev_risk_on = risk_on
                risk_on = desired_risk_on
                if prev_risk_on != risk_on:
                    ctr["risk_switches"] += 1
                    risk_switches.append({"day": str(day.date()), "from": prev_risk_on, "to": risk_on, "diag": diag})
                    log_event(f"[RISK] {day.date()} risk_on {prev_risk_on}->{risk_on} ({diag.get('reason')})")

            if not risk_on:
                ctr["riskoff_in_bull_days"] += 1

        else:
            risk_on = False  # in BEAR we do not hold SPY anyway

        # --- base target (trade at day Open) ---
        if regime == "BEAR":
            desired_base = bear_base  # None if CASH
        else:
            # BULL: if risk_on then SPY else go defensive base (BIL) if available else CASH
            desired_base = bull_base if risk_on else bear_base

        # Exit any base that is not desired_base
        for t in list(p.positions.keys()):
            if t in base_set and t != desired_base:
                sell_position(p, market, t, day, cfg.commission_rate, f"BASE_SWITCH->{desired_base}")
                if t == bull_base:
                    ctr["base_sell"] += 1
                else:
                    ctr["bear_sell"] += 1
                log_event(f"[BASE] {day.date()} SELL {t} -> desired {desired_base}")

        # Enter desired_base if not held
        if desired_base is not None and desired_base not in p.positions and p.cash > 1.0:
            buy_amt = p.cash * (1.0 - cfg.cash_reserve)
            if buy_amt > 1.0:
                buy_position(p, market, desired_base, day, cfg.commission_rate, buy_amt, f"BASE_ENTER({regime}|risk_on={risk_on})")
                if desired_base == bull_base:
                    ctr["base_buy"] += 1
                else:
                    ctr["bear_buy"] += 1
                log_event(f"[BASE] {day.date()} BUY {desired_base} amt={buy_amt:.2f} cash_reserve={cfg.cash_reserve:.2f}")

        # --- exits (satellites only) ---
        for t, pos in list(p.positions.items()):
            if t in base_set:
                continue
            df = market.get(t)
            if df is None:
                continue
            if atr_exits:
                should, reason = atr_exit_should_sell(cfg, pos, df, prev_day)
            else:
                should, reason = False, ""
            if should:
                sell_position(p, market, t, day, cfg.commission_rate, reason)
                log_event(f"[SAT] {day.date()} SELL {t} reason={reason}")

        # --- cooldown ---
        if cooldown > 0:
            cooldown -= 1
            ctr["cooldown_skips"] += 1

        # --- entries ---
        if cooldown == 0:
            lookback_end = (pd.Timestamp(day).to_pydatetime().date() - timedelta(days=1)).strftime("%Y-%m-%d")
            headlines = gather_news_with_lookback(cfg, news_map, pd.Timestamp(day)) if llm_active else []

            candidates: List[Tuple[str, float, float, str]] = []
            for t in targets:
                if regime == "BEAR" and bear_no_high_beta and (t in cfg.high_beta):
                    ctr["bear_block_skips"] += 1
                    continue

                df = market.get(t)
                if df is None:
                    continue

                ok, rsi = oversold_rebound(df, prev_day, cfg)
                if not ok:
                    continue

                ctr["oversold_hits"] += 1

                if ai_mode == "off":
                    # technical-only score
                    score = 1.0 + max(0.0, (cfg.oversold_rsi - rsi) / max(1e-6, cfg.oversold_rsi))
                    candidates.append((t, score, rsi, "TECH_ONLY"))
                else:
                    ctr["llm_calls"] += 1
                    is_def = t in cfg.defensive
                    res = llm.analyze(lookback_end, headlines, t, regime, is_def)
                    decision = res.get("decision", "IGNORE")
                    conf = float(res.get("confidence", 0.0))
                    reason = res.get("reason", "")

                    if decision == "BUY_DIP":
                        ctr["llm_buy"] += 1
                    else:
                        ctr["llm_ignore"] += 1

                    if (llm_conf_gate is not None) and (conf < llm_conf_gate):
                        ctr["conf_gate_reject"] += 1
                        continue

                    if ai_mode == "gate":
                        if decision != "BUY_DIP":
                            continue
                        score = conf
                        candidates.append((t, score, rsi, f"LLM_GATE | {reason}"))
                    else:
                        tech = 1.0 + max(0.0, (cfg.oversold_rsi - rsi) / max(1e-6, cfg.oversold_rsi))
                        score = 0.6 * conf + 0.4 * tech
                        candidates.append((t, score, rsi, f"LLM_RANK({decision}) | {reason}"))

            if candidates:
                ctr["candidates_total"] += len(candidates)
                candidates.sort(key=lambda x: (-x[1], x[2]))
                chosen = candidates[: max(1, int(topk))]
                ctr["chosen_total"] += len(chosen)

                equity = p.value(market, prev_day, "Close")

                # satellites reserve (separate)
                reserve_cash = cfg.sat_cash_buffer * equity

                base_t = desired_base  # base currently desired (might be None)

                for (t, score, rsi, reason) in chosen:
                    if t in p.positions:
                        continue

                    df = market[t]
                    desired = size_for_asset(df, prev_day, equity, max_pos=max_pos, vol_target=vol_target)
                    if desired <= 1.0:
                        continue

                    available_cash = max(0.0, p.cash - reserve_cash)

                    if fund_from_base and base_t is not None and available_cash < min(desired, equity):
                        ensure_cash_from_base(p, market, base_t, day, cfg.commission_rate, needed_cash=min(desired, equity))
                        available_cash = max(0.0, p.cash - reserve_cash)

                    spend = min(desired, available_cash)
                    if spend <= 1.0:
                        ctr["cash_short"] += 1
                        log_event(f"[SAT] {day.date()} SKIP {t} cash_short | need~{desired:.2f} avail~{available_cash:.2f} reserve={reserve_cash:.2f}")
                        continue

                    buy_position(
                        p, market, t, day, cfg.commission_rate, spend,
                        f"{reason} | score={score:.2f}, rsi={rsi:.1f} | regime={regime}"
                    )
                    ctr["buys_satellite"] += 1
                    cooldown = cfg.cooldown_days
                    log_event(f"[SAT] {day.date()} BUY {t} spend={spend:.2f} score={score:.2f} rsi={rsi:.1f}")

        # --- daily record ---
        equity_close = p.value(market, day, "Close")
        cash = float(p.cash)
        base_notional = 0.0
        base_ticker = desired_base or "CASH"
        if desired_base is not None:
            base_notional = p.notional(market, day, desired_base, "Close")

        sat_notional = p.positions_notional_ex_base(market, day, base_set)

        p.daily_history.append({
            "Date": day,
            "Equity": equity_close,
            "Cash": cash,
            "BaseTicker": base_ticker,
            "BaseNotional": base_notional,
            "SatNotional": sat_notional,
            "Regime": regime,
            "RiskOn": bool(risk_on),
            "SpyClosePrev": None if np.isnan(spy_close) else float(spy_close),
            "SpySMA200Prev": None if np.isnan(spy_sma) else float(spy_sma),
        })

        if p.cash < -1e-6:
            raise RuntimeError(f"Negative cash detected: {p.cash}")

    equity_df = pd.DataFrame(p.daily_history)
    equity_df["Date"] = pd.to_datetime(equity_df["Date"])
    equity_df.sort_values("Date", inplace=True)

    metrics_all = compute_metrics_from_equity(equity_df[["Date", "Equity"]].copy())

    logs = pd.DataFrame(p.trade_log)
    return {
        "equity_df": equity_df if return_dfs else None,
        "trade_df": logs if return_dfs else None,
        "metrics_all": metrics_all,
        "ctr": ctr,
        "regime_switches": regime_switches,
        "risk_switches": risk_switches,
        "llm_active": llm_active,
        "ai_mode_used": ai_mode,
    }


# -----------------------------
# One run (pretty print + save)
# -----------------------------
def run_one(args: argparse.Namespace) -> None:
    cfg = StrategyConfig()

    # years
    if args.years:
        years = tuple(int(x) for x in args.years.split(","))
        cfg.years = years

    # core params
    cfg.bear_asset = str(args.bear_asset).upper().strip()
    cfg.regime_confirm_days = int(args.regime_confirm_days)
    cfg.cash_reserve = float(args.cash_reserve)
    cfg.sat_cash_buffer = float(args.sat_cash_buffer)

    cfg.use_sat_trend_filter = bool(args.use_sat_trend_filter)
    cfg.sat_trend_sma_days = int(args.sat_trend_sma_days)

    cfg.oversold_rsi = float(args.oversold_rsi)
    cfg.confirm_rebound = bool(args.confirm_rebound)
    cfg.cooldown_days = int(args.cooldown_days)

    cfg.base_mom_filter = bool(args.base_mom_filter)
    cfg.base_mom_sma_days = int(args.base_mom_sma_days)
    cfg.base_mom_return_days = int(args.base_mom_return_days)
    cfg.base_mom_confirm_days = int(args.base_mom_confirm_days)

    max_pos = float(args.max_pos)
    vol_target = None if args.no_vol_target else float(args.vol_target)
    atr_exits = not bool(args.no_atr_exits)
    bear_no_high_beta = not bool(args.allow_high_beta_in_bear)
    llm_conf_gate = None if args.no_conf_gate else float(args.llm_conf_gate)
    topk = int(args.topk)

    # tickers download once
    targets = list(cfg.high_beta) + list(cfg.defensive)
    tickers = [cfg.base_asset] + targets
    if cfg.bear_asset != "CASH":
        tickers.append(cfg.bear_asset)

    market = download_market_data(sorted(set(tickers)), cfg)

    if args.ai_mode in ("gate", "rank") and (args.no_ai or genai is None or not os.environ.get("GOOGLE_API_KEY")):
        print("🗞️ News map: skipped (LLM not used)\n")
    else:
        print("🗞️ News map: depends on LLM mode (built only if actually used)\n")

    print(f"🚀 {cfg.strategy_name} | {cfg.version}")
    print(f"ai_mode={args.ai_mode} | Fee={cfg.commission_rate*100:.2f}% | max_pos={max_pos} | vol_target={vol_target}")
    print(f"cash_reserve={cfg.cash_reserve:.2f} | sat_cash_buffer={cfg.sat_cash_buffer:.2f}")
    print(f"regime={cfg.base_asset} SMA{cfg.regime_sma_days} confirm_days={cfg.regime_confirm_days} | bear_asset={cfg.bear_asset}")
    print(f"atr_exits={atr_exits} | bear_no_high_beta={bear_no_high_beta} | llm_conf_gate={llm_conf_gate} | topk={topk}")
    print(f"use_sat_trend_filter={cfg.use_sat_trend_filter} (SMA{cfg.sat_trend_sma_days}) | confirm_rebound={cfg.confirm_rebound}")
    print(f"base_mom_filter={cfg.base_mom_filter} (SMA{cfg.base_mom_sma_days}, ret{cfg.base_mom_return_days}, confirm={cfg.base_mom_confirm_days})")
    print(f"fund_from_base={args.fund_from_base}\n")

    res = backtest_core(
        cfg, market, cfg.years,
        ai_mode=args.ai_mode,
        max_pos=max_pos,
        vol_target=vol_target,
        atr_exits=atr_exits,
        bear_no_high_beta=bear_no_high_beta,
        llm_conf_gate=llm_conf_gate,
        topk=topk,
        fund_from_base=bool(args.fund_from_base),
        no_ai=bool(args.no_ai),
        debug=bool(args.debug),
        debug_events=bool(args.debug_events),
        return_dfs=True,
    )

    equity_df: pd.DataFrame = res["equity_df"]
    trade_df: pd.DataFrame = res["trade_df"]
    m = res["metrics_all"]
    final_equity = float(equity_df["Equity"].iloc[-1])

    print("\n" + "=" * 60)
    print(f"🏆 {cfg.strategy_name} — Results ({cfg.years[0]}–{cfg.years[-1]})")
    print("=" * 60)
    print(f"💰 Final Balance : ${final_equity:.2f}")
    print(f"📈 Total Return  : {m['total_return']*100:.2f}%")
    print(f"📊 Sharpe Ratio  : {m['sharpe']:.2f}")
    print(f"📉 Max Drawdown  : {m['mdd']*100:.2f}%")
    print("-" * 60)

    # yearly
    equity_df["Year"] = pd.to_datetime(equity_df["Date"]).dt.year
    print("\n📅 Performance by Year")
    print(f"{'Year':<6} | {'Return':<10} | {'Sharpe':<8} | {'MDD':<8}")
    print("-" * 40)
    for y in cfg.years:
        y_df = equity_df[equity_df["Year"] == y][["Date", "Equity"]].copy()
        if not y_df.empty:
            my = compute_metrics_from_equity(y_df)
            print(f"{y:<6} | {my['total_return']*100:>7.2f}% | {my['sharpe']:>8.2f} | {my['mdd']*100:>7.2f}%")

    # attribution
    if not trade_df.empty:
        sells = trade_df[trade_df["Action"] == "SELL"].copy()
        if not sells.empty:
            attr = sells.groupby("Ticker").agg(PnL=("PnL", "sum"), Trades=("PnL", "count")).sort_values("PnL", ascending=False)
            print("\n📊 PnL Attribution (realized) by Ticker")
            print(attr.to_string())

        counts = trade_df.groupby(["Ticker", "Action"]).size().unstack(fill_value=0)
        print("\n🧾 Trade counts")
        print(counts.to_string())

    # debug counters
    if args.debug:
        print("\n🔎 DEBUG COUNTERS")
        for k, v in res["ctr"].items():
            print(f"  - {k}: {v}")

        if res["regime_switches"]:
            print("\n🔁 REGIME SWITCHES (hysteresis-applied)")
            for s in res["regime_switches"][:50]:
                pc = s["prev_close"]
                ps = s["prev_sma"]
                print(f"  - {s['day']}: {s['from']} -> {s['to']} | prev_close={pc:.2f} | prev_SMA={ps:.2f} | raw_bull={s['raw_bull']}")

        if res["risk_switches"]:
            print("\n🧭 BASE RISK-ON SWITCHES")
            for s in res["risk_switches"][:50]:
                print(f"  - {s['day']}: {s['from']} -> {s['to']} | {s['diag'].get('reason')}")

    # save
    trade_df.to_csv("trade_log_v28.csv", index=False)
    equity_df.to_csv("equity_history_v28.csv", index=False)
    print("\nSaved: trade_log_v28.csv, equity_history_v28.csv")
    print(f"Cache: {cfg.cache_file}")


# -----------------------------
# Sweep (grid / random) with walk-forward scoring
# -----------------------------
def run_sweep(args: argparse.Namespace) -> None:
    cfg = StrategyConfig()

    # years
    years = tuple(int(x) for x in (args.years.split(",") if args.years else "2022,2023,2024".split(",")))
    cfg.years = years

    train_years = [int(x) for x in (args.train_years.split(",") if args.train_years else "2022,2023".split(","))]
    test_years = [int(x) for x in (args.test_years.split(",") if args.test_years else "2024".split(","))]

    cfg.bear_asset = str(args.bear_asset).upper().strip()
    cfg.use_sat_trend_filter = bool(args.use_sat_trend_filter)
    cfg.sat_trend_sma_days = int(args.sat_trend_sma_days)
    cfg.confirm_rebound = bool(args.confirm_rebound)

    # fixed flags
    atr_exits = not bool(args.no_atr_exits)
    bear_no_high_beta = not bool(args.allow_high_beta_in_bear)
    llm_conf_gate = None if args.no_conf_gate else float(args.llm_conf_gate)
    topk_list = [1, 2] if args.sweep_topk == "both" else [int(args.topk)]
    no_ai = True  # sweep defaults to no LLM for speed/repro

    # download once
    targets = list(cfg.high_beta) + list(cfg.defensive)
    tickers = [cfg.base_asset] + targets
    if cfg.bear_asset != "CASH":
        tickers.append(cfg.bear_asset)

    market = download_market_data(sorted(set(tickers)), cfg)

    # define search space (tunable)
    cash_reserves = [float(x) for x in args.sweep_cash_reserve.split(",")] if args.sweep_cash_reserve else [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    oversold_rsis = [float(x) for x in args.sweep_oversold.split(",")] if args.sweep_oversold else [30, 35, 40]
    cooldowns = [int(x) for x in args.sweep_cooldown.split(",")] if args.sweep_cooldown else [3, 5, 7]
    max_positions = [float(x) for x in args.sweep_max_pos.split(",")] if args.sweep_max_pos else [0.25, 0.35]
    vol_targets = [None] if args.no_vol_target else [float(args.vol_target)]  # keep fixed unless you want expand
    regime_confirms = [int(x) for x in args.sweep_regime_confirm.split(",")] if args.sweep_regime_confirm else [1, 3, 5]

    # optional base mom filter sweep (off by default; you can turn on later)
    base_mom_filter_vals = [False] if not args.sweep_base_mom else [False, True]

    grid = list(itertools.product(
        cash_reserves, oversold_rsis, cooldowns, max_positions, topk_list, regime_confirms, base_mom_filter_vals
    ))

    # random sample if too big
    if args.sweep_samples and args.sweep_samples > 0 and args.sweep_samples < len(grid):
        random.seed(int(args.sweep_seed))
        grid = random.sample(grid, int(args.sweep_samples))

    results = []
    t0 = time.time()

    for (cash_reserve, oversold_rsi, cooldown, max_pos, topk, reg_confirm, base_mom_filter) in grid:
        cfg.cash_reserve = float(cash_reserve)
        cfg.oversold_rsi = float(oversold_rsi)
        cfg.cooldown_days = int(cooldown)
        cfg.regime_confirm_days = int(reg_confirm)
        cfg.base_mom_filter = bool(base_mom_filter)
        cfg.sat_cash_buffer = float(args.sat_cash_buffer)

        res = backtest_core(
            cfg, market, cfg.years,
            ai_mode="off",
            max_pos=float(max_pos),
            vol_target=vol_targets[0],
            atr_exits=atr_exits,
            bear_no_high_beta=bear_no_high_beta,
            llm_conf_gate=llm_conf_gate,
            topk=int(topk),
            fund_from_base=bool(args.fund_from_base),
            no_ai=no_ai,
            debug=False,
            debug_events=False,
            return_dfs=True,
        )

        eq = res["equity_df"][["Date", "Equity"]].copy()
        train_df = slice_years(eq, train_years)
        test_df = slice_years(eq, test_years)

        mt = compute_metrics_from_equity(train_df)
        ms = compute_metrics_from_equity(test_df)
        mall = res["metrics_all"]

        results.append({
            "cash_reserve": cash_reserve,
            "oversold_rsi": oversold_rsi,
            "cooldown_days": cooldown,
            "max_pos": max_pos,
            "topk": topk,
            "regime_confirm_days": reg_confirm,
            "base_mom_filter": base_mom_filter,
            "train_sharpe": mt["sharpe"],
            "train_return": mt["total_return"],
            "train_mdd": mt["mdd"],
            "test_sharpe": ms["sharpe"],
            "test_return": ms["total_return"],
            "test_mdd": ms["mdd"],
            "all_sharpe": mall["sharpe"],
            "all_return": mall["total_return"],
            "all_mdd": mall["mdd"],
        })

    df = pd.DataFrame(results)

    # objective: pick by test_sharpe primarily, with mdd constraint if given
    if args.sweep_mdd_limit is not None:
        mdd_lim = float(args.sweep_mdd_limit)  # e.g., -0.15
        df = df[df["all_mdd"] >= mdd_lim]

    # rank: test_sharpe -> all_sharpe -> all_return
    df = df.sort_values(["test_sharpe", "all_sharpe", "all_return"], ascending=[False, False, False])

    out_csv = args.sweep_out or "sweep_results_v28.csv"
    df.to_csv(out_csv, index=False)

    elapsed = time.time() - t0
    print("\n" + "=" * 70)
    print(f"🔍 SWEEP DONE | runs={len(df)} | elapsed={elapsed:.1f}s | saved={out_csv}")
    print(f"Train years={train_years} | Test years={test_years}")
    print("=" * 70)

    print("\n🏁 Top 10 configs (ranked by test_sharpe)")
    show = df.head(10).copy()
    cols = [
        "cash_reserve", "oversold_rsi", "cooldown_days", "max_pos", "topk", "regime_confirm_days", "base_mom_filter",
        "train_sharpe", "test_sharpe", "all_sharpe", "all_return", "all_mdd"
    ]
    print(show[cols].to_string(index=False))

    best = df.iloc[0].to_dict()
    print("\n✅ Best-by-test_sharpe (suggested next run):")
    cmd = (
        f"python gemini_backtest_v28.py --ai_mode off --debug \\\n"
        f"  --bear_asset {cfg.bear_asset} --regime_confirm_days {int(best['regime_confirm_days'])} \\\n"
        f"  --cash_reserve {best['cash_reserve']} --sat_cash_buffer {float(args.sat_cash_buffer)} \\\n"
        f"  --use_sat_trend_filter --sat_trend_sma_days {cfg.sat_trend_sma_days} \\\n"
        f"  --oversold_rsi {best['oversold_rsi']} --confirm_rebound --cooldown_days {int(best['cooldown_days'])} \\\n"
        f"  --max_pos {best['max_pos']} --topk {int(best['topk'])} "
    )
    if bool(best["base_mom_filter"]):
        cmd += f" --base_mom_filter --base_mom_sma_days {cfg.base_mom_sma_days} --base_mom_return_days {cfg.base_mom_return_days}"
    print(cmd)


# -----------------------------
# CLI
# -----------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()

    # mode
    p.add_argument("--sweep", action="store_true", help="Run parameter sweep (walk-forward scoring).")
    p.add_argument("--years", type=str, default="2022,2023,2024")
    p.add_argument("--train_years", type=str, default="2022,2023")
    p.add_argument("--test_years", type=str, default="2024")

    # main knobs
    p.add_argument("--ai_mode", type=str, default="off", choices=["gate", "rank", "off"])
    p.add_argument("--no_ai", action="store_true")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--debug_events", action="store_true", help="Print event-level reasons (more verbose).")

    p.add_argument("--max_pos", type=float, default=0.35)
    p.add_argument("--vol_target", type=float, default=0.12)
    p.add_argument("--no_vol_target", action="store_true")

    p.add_argument("--no_atr_exits", action="store_true")
    p.add_argument("--allow_high_beta_in_bear", action="store_true")

    p.add_argument("--llm_conf_gate", type=float, default=0.70)
    p.add_argument("--no_conf_gate", action="store_true")

    p.add_argument("--topk", type=int, default=2)
    p.add_argument("--confirm_rebound", action="store_true")

    p.add_argument("--use_sat_trend_filter", action="store_true")
    p.add_argument("--sat_trend_sma_days", type=int, default=200)

    p.add_argument("--fund_from_base", action="store_true")

    p.add_argument("--cash_reserve", type=float, default=0.20)
    p.add_argument("--sat_cash_buffer", type=float, default=0.0)
    p.add_argument("--oversold_rsi", type=float, default=40.0)
    p.add_argument("--cooldown_days", type=int, default=5)

    p.add_argument("--regime_confirm_days", type=int, default=3)
    p.add_argument("--bear_asset", type=str, default="BIL", help="CASH | BIL | SGOV")

    # base momentum filter (optional)
    p.add_argument("--base_mom_filter", action="store_true")
    p.add_argument("--base_mom_sma_days", type=int, default=50)
    p.add_argument("--base_mom_return_days", type=int, default=20)
    p.add_argument("--base_mom_confirm_days", type=int, default=0)

    # sweep controls
    p.add_argument("--sweep_samples", type=int, default=0, help="If >0, random-sample this many configs from grid.")
    p.add_argument("--sweep_seed", type=int, default=0)
    p.add_argument("--sweep_out", type=str, default="sweep_results_v28.csv")
    p.add_argument("--sweep_mdd_limit", type=float, default=None, help="Filter configs whose all_mdd < limit. Example: -0.15")

    p.add_argument("--sweep_cash_reserve", type=str, default="")
    p.add_argument("--sweep_oversold", type=str, default="")
    p.add_argument("--sweep_cooldown", type=str, default="")
    p.add_argument("--sweep_max_pos", type=str, default="")
    p.add_argument("--sweep_regime_confirm", type=str, default="")
    p.add_argument("--sweep_topk", type=str, default="both", choices=["both", "fixed"])
    p.add_argument("--sweep_base_mom", action="store_true", help="Include base_mom_filter in sweep search space.")

    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.sweep:
        # sweep runs technical-only by default for speed/repro; then you can rerun best config with LLM if desired
        run_sweep(args)
    else:
        run_one(args)


if __name__ == "__main__":
    main()
