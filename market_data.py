import re
from datetime import datetime

import pandas as pd

from config import CACHE_DIR


def normalize_ticker(value, auto_vn=True):
    ticker = value.strip().upper()
    if not ticker or not re.fullmatch(r"[A-Z0-9^.=\-]{1,20}", ticker):
        raise ValueError("Ma co phieu khong hop le.")
    if auto_vn and "." not in ticker and not ticker.startswith("^"):
        ticker += ".VN"
    return ticker


def _cache_path(ticker, period):
    safe = re.sub(r"[^A-Z0-9]", "_", ticker)
    return CACHE_DIR / f"{safe}_{period}.csv"


def _standardize(data):
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [name for name in required if name not in data.columns]
    if missing:
        raise ValueError(f"Du lieu thieu cot: {', '.join(missing)}")
    result = data[required].copy()
    result.index = pd.to_datetime(result.index)
    if result.index.tz is not None:
        result.index = result.index.tz_localize(None)
    result = result.sort_index()
    result = result[~result.index.duplicated(keep="last")]
    result = result.dropna(subset=["Close"])
    result = result[(result["Close"] > 0) & (result["Volume"] >= 0)]
    if len(result) < 300:
        raise ValueError("Can it nhat 300 phien de huan luyen va backtest.")
    return result


def load_history(ticker, period="5y"):
    cache_file = _cache_path(ticker, period)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        import yfinance as yf

        raw = yf.Ticker(ticker).history(
            period=period, interval="1d", auto_adjust=True, actions=False,
        )
        data = _standardize(raw)
        data.to_csv(cache_file, encoding="utf-8")
        return data, {
            "status": "Truc tuyen",
            "source": "Yahoo Finance qua yfinance",
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
    except Exception as error:
        if not cache_file.exists():
            raise RuntimeError(
                "Khong tai duoc du lieu va chua co ban luu tam. "
                f"Chi tiet: {error}"
            ) from error
        cached = pd.read_csv(cache_file, index_col=0, parse_dates=True)
        data = _standardize(cached)
        updated = datetime.fromtimestamp(cache_file.stat().st_mtime)
        return data, {
            "status": "Ban luu tam",
            "source": "Tep CSV tren may",
            "updated_at": updated.strftime("%Y-%m-%d %H:%M:%S"),
            "warning": str(error),
        }


def load_latest_quote(ticker, fallback_close):
    try:
        import yfinance as yf

        intraday = yf.Ticker(ticker).history(
            period="5d", interval="1m", auto_adjust=True, actions=False,
        )
        if intraday.empty:
            raise ValueError("Khong co du lieu trong phien.")
        value = float(intraday["Close"].dropna().iloc[-1])
        timestamp = pd.Timestamp(intraday.index[-1])
        return value, str(timestamp), "Du lieu trong phien moi nhat co san"
    except Exception:
        return float(fallback_close), "Phien giao dich gan nhat", "Gia dong cua gan nhat"
