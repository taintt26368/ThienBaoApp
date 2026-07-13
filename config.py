from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "data" / "cache"
HORIZON = 5
BUY_THRESHOLD = 0.60
SELL_THRESHOLD = 0.40
TRADING_DAYS = 252

FEATURES = [
    "return_1", "return_5", "return_10", "sma_5_gap", "sma_20_gap",
    "sma_50_gap", "ema_gap", "rsi_14", "macd_gap", "bb_position",
    "bb_width", "atr_ratio", "volume_ratio", "volatility_20",
]

