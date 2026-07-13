import numpy as np
import pandas as pd

from config import TRADING_DAYS


def max_drawdown(equity):
    drawdown = equity / equity.cummax() - 1
    return float(drawdown.min())


def risk_metrics(data):
    returns = data["Close"].pct_change().dropna()
    negative = returns[returns < 0]
    std = returns.std()
    downside = negative.std()
    volatility = std * np.sqrt(TRADING_DAYS)
    sharpe = returns.mean() / std * np.sqrt(TRADING_DAYS) if np.isfinite(std) and std > 0 else 0
    sortino = returns.mean() / downside * np.sqrt(TRADING_DAYS) if np.isfinite(downside) and downside > 0 else 0
    fifth_percentile = returns.quantile(0.05)
    var_95 = max(0.0, -fifth_percentile)
    tail = returns[returns <= fifth_percentile]
    cvar_95 = max(0.0, -tail.mean()) if len(tail) else 0
    equity = (1 + returns).cumprod()
    return {
        "annual_volatility": float(volatility),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "var_95": float(var_95),
        "cvar_95": float(cvar_95),
        "max_drawdown": max_drawdown(equity),
    }


def risk_level(metrics):
    points = 0
    points += metrics["annual_volatility"] >= 0.35
    points += abs(metrics["max_drawdown"]) >= 0.25
    points += metrics["var_95"] >= 0.03
    if points >= 2:
        return "CAO"
    if points == 1:
        return "TRUNG BINH"
    return "THAP"


def run_backtest(test_result, initial_capital=100_000_000, fee=0.0015, slippage=0.0005):
    result = test_result.copy()
    desired = []
    current = 0
    for signal in result["signal"]:
        if signal == "MUA":
            current = 1
        elif signal == "BAN":
            current = 0
        desired.append(current)

    result["desired_position"] = desired
    result["position"] = result["desired_position"].shift(1).fillna(0)
    result["market_return"] = result["Close"].pct_change().fillna(0)
    result["turnover"] = result["position"].diff().abs().fillna(result["position"].abs())
    result["strategy_return"] = (
        result["position"] * result["market_return"]
        - result["turnover"] * (fee + slippage)
    )
    result["strategy_equity"] = initial_capital * (1 + result["strategy_return"]).cumprod()
    result["benchmark_equity"] = initial_capital * (1 + result["market_return"]).cumprod()

    days = max(len(result), 1)
    strategy_total = result["strategy_equity"].iloc[-1] / initial_capital - 1
    benchmark_total = result["benchmark_equity"].iloc[-1] / initial_capital - 1
    annual_return = (1 + strategy_total) ** (TRADING_DAYS / days) - 1 if strategy_total > -1 else -1
    active = result.loc[result["position"] > 0, "strategy_return"]
    std = result["strategy_return"].std()
    downside = result.loc[result["strategy_return"] < 0, "strategy_return"].std()
    valid_std = np.isfinite(std) and std > 0
    valid_downside = np.isfinite(downside) and downside > 0
    metrics = {
        "ending_capital": float(result["strategy_equity"].iloc[-1]),
        "total_return": float(strategy_total),
        "annual_return": float(annual_return),
        "benchmark_return": float(benchmark_total),
        "max_drawdown": max_drawdown(result["strategy_equity"]),
        "sharpe": float(result["strategy_return"].mean() / std * np.sqrt(TRADING_DAYS)) if valid_std else 0,
        "sortino": float(result["strategy_return"].mean() / downside * np.sqrt(TRADING_DAYS)) if valid_downside else 0,
        "transactions": int((result["turnover"] > 0).sum()),
        "profitable_session_rate": float((active > 0).mean()) if len(active) else 0,
    }
    return result, metrics
