import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backtest_service import risk_level, risk_metrics, run_backtest
from market_data import load_history, load_latest_quote, normalize_ticker
from technical_model import train_and_analyze

st.set_page_config(page_title="DSS dau tu chung khoan", layout="wide")
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.2rem; max-width: 1250px;}
    .signal {padding: 16px; border-radius: 10px; background: #f0fdfa; border-left: 6px solid #0f766e;}
    .stButton > button {width: 100%; background: #0f766e; color: white;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("He thong ho tro ra quyet dinh dau tu chung khoan")
st.caption("Phan tich ky thuat, hoc may, danh gia rui ro va backtesting")
st.warning(
    "Day la phan mem hoc tap va nghien cuu. Ket qua khong phai tu van dau tu, "
    "khong bao dam loi nhuan va khong tu dong dat lenh."
)

with st.sidebar:
    st.header("Cau hinh")
    raw_ticker = st.text_input("Ma co phieu", "FPT")
    auto_vn = st.checkbox("Tu dong them .VN", value=True)
    period = st.selectbox("Du lieu lich su", ["3y", "5y", "10y"], index=1)
    capital = st.number_input("Von ban dau", 10_000_000, 10_000_000_000, 100_000_000, 10_000_000)
    fee_pct = st.number_input("Phi giao dich (%)", 0.0, 2.0, 0.15, 0.01)
    slippage_pct = st.number_input("Do truot gia (%)", 0.0, 1.0, 0.05, 0.01)
    analyze_button = st.button("Tai du lieu va phan tich", type="primary")
    page = st.radio(
        "Chuc nang",
        ["Tong quan", "Phan tich ky thuat", "Mo hinh", "Backtesting", "Du lieu va gioi han"],
    )


@st.cache_data(ttl=900, show_spinner=False)
def cached_history(ticker, selected_period):
    return load_history(ticker, selected_period)


def price_chart(frame):
    display = frame.tail(300)
    chart = go.Figure()
    chart.add_trace(go.Candlestick(
        x=display.index, open=display["Open"], high=display["High"],
        low=display["Low"], close=display["Close"], name="Gia",
    ))
    chart.add_trace(go.Scatter(x=display.index, y=display["sma_20"], name="SMA20"))
    chart.add_trace(go.Scatter(x=display.index, y=display["sma_50"], name="SMA50"))
    chart.update_layout(height=520, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=30, b=10))
    return chart


def percent(value):
    return f"{value:.2%}"


if analyze_button:
    try:
        ticker = normalize_ticker(raw_ticker, auto_vn)
        with st.spinner("Dang tai du lieu va huan luyen mo hinh..."):
            data, metadata = cached_history(ticker, period)
            trading_cost = 2 * (fee_pct + slippage_pct) / 100
            analysis = train_and_analyze(data, trading_cost)
            quote = load_latest_quote(ticker, data["Close"].iloc[-1])
            risk = risk_metrics(data)
            backtest_data, backtest_metrics = run_backtest(
                analysis["test_result"], capital, fee_pct / 100, slippage_pct / 100
            )
        st.session_state.stock_result = {
            "ticker": ticker, "data": data, "metadata": metadata,
            "analysis": analysis, "quote": quote, "risk": risk,
            "backtest_data": backtest_data, "backtest_metrics": backtest_metrics,
        }
    except Exception as error:
        st.error(f"Khong the phan tich: {error}")


if "stock_result" not in st.session_state:
    st.info("Nhap ma co phieu va bam 'Tai du lieu va phan tich'.")
    st.stop()

result = st.session_state.stock_result
ticker = result["ticker"]
data = result["data"]
metadata = result["metadata"]
analysis = result["analysis"]
quote_value, quote_time, quote_type = result["quote"]

st.subheader(f"{ticker} | {metadata['status']} | Cap nhat: {metadata['updated_at']}")
if metadata.get("warning"):
    st.warning("Dang dung ban luu tam do Yahoo Finance khong phan hoi.")

if page == "Tong quan":
    latest = analysis["latest_row"]
    columns = st.columns(5)
    columns[0].metric("Gia moi nhat", f"{quote_value:,.2f}")
    columns[1].metric("Xac suat tang 5 phien", percent(analysis["latest_probability"]))
    columns[2].metric("Khuyen nghi", analysis["latest_signal"])
    columns[3].metric("RSI14", f"{latest['rsi_14']:.1f}")
    columns[4].metric("Muc rui ro", risk_level(result["risk"]))
    st.caption(f"{quote_type}: {quote_time}")
    st.markdown(
        f"<div class='signal'><h2>{analysis['latest_signal']}</h2>"
        f"<p>Mo hinh duoc chon: <b>{analysis['selected_model']}</b></p></div>",
        unsafe_allow_html=True,
    )
    st.write("Co so tao khuyen nghi:")
    for reason in analysis["reasons"]:
        st.write(f"- {reason}")
    st.plotly_chart(price_chart(analysis["frame"]), use_container_width=True)
    st.info("GIU co nghia la tin hieu chua du manh hoac cac chi bao chua dong thuan.")

elif page == "Phan tich ky thuat":
    frame = analysis["frame"]
    st.plotly_chart(price_chart(frame), use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        rsi_chart = go.Figure(go.Scatter(x=frame.index[-300:], y=frame["rsi_14"].tail(300), name="RSI14"))
        rsi_chart.add_hline(y=70, line_dash="dash", line_color="red")
        rsi_chart.add_hline(y=30, line_dash="dash", line_color="green")
        rsi_chart.update_layout(title="RSI14", height=330, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(rsi_chart, use_container_width=True)
    with c2:
        macd_chart = go.Figure()
        macd_chart.add_trace(go.Scatter(x=frame.index[-300:], y=frame["macd"].tail(300), name="MACD"))
        macd_chart.add_trace(go.Scatter(x=frame.index[-300:], y=frame["macd_signal"].tail(300), name="Tin hieu"))
        macd_chart.update_layout(title="MACD", height=330, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(macd_chart, use_container_width=True)

    st.subheader("Danh gia rui ro lich su")
    risk = result["risk"]
    risk_cols = st.columns(5)
    risk_cols[0].metric("Bien dong nam", percent(risk["annual_volatility"]))
    risk_cols[1].metric("Sut giam lon nhat", percent(risk["max_drawdown"]))
    risk_cols[2].metric("VaR 95% mot phien", percent(risk["var_95"]))
    risk_cols[3].metric("CVaR 95% mot phien", percent(risk["cvar_95"]))
    risk_cols[4].metric("Sharpe", f"{risk['sharpe']:.2f}")
    st.caption("Muc rui ro la quy tac tham chieu dua tren bien dong, sut giam va VaR; khong phai xep hang chinh thuc.")

elif page == "Mo hinh":
    metrics = analysis["test_metrics"]
    st.subheader("Ket qua tren tap kiem tra cuoi")
    cols = st.columns(6)
    items = [
        ("Accuracy", "accuracy"), ("Balanced accuracy", "balanced_accuracy"),
        ("Precision", "precision"), ("Recall", "recall"),
        ("F1-score", "f1"), ("ROC-AUC", "roc_auc"),
    ]
    for col, (label, key) in zip(cols, items):
        col.metric(label, percent(metrics[key]))

    comparison = pd.DataFrame(analysis["comparison"]).drop(columns="confusion_matrix")
    comparison = comparison.rename(columns={
        "model": "Mo hinh", "selection_score": "Diem chon",
        "accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy",
        "precision": "Precision", "recall": "Recall", "f1": "F1-score",
        "roc_auc": "ROC-AUC",
    })
    st.subheader("So sanh tren tap xac thuc")
    st.dataframe(comparison.style.format({name: "{:.2%}" for name in comparison.columns if name != "Mo hinh"}), use_container_width=True)

    matrix = pd.DataFrame(
        metrics["confusion_matrix"],
        index=["Thuc te giam/khong tang", "Thuc te tang"],
        columns=["Du bao giam/khong tang", "Du bao tang"],
    )
    st.subheader("Ma tran nham lan")
    st.dataframe(matrix, use_container_width=True)
    split = analysis["split"]
    st.caption(
        f"Huan luyen den {split['train_end']}; xac thuc {split['validation_start']} - "
        f"{split['validation_end']}; kiem tra {split['test_start']} - {split['test_end']}. "
        "Co khoang cach loai tru 5 phien giua cac tap."
    )
    st.warning("Hieu nang qua khu khong bao dam hieu nang trong tuong lai.")

elif page == "Backtesting":
    backtest_data = result["backtest_data"]
    metrics = result["backtest_metrics"]
    st.subheader("Backtest tren tap kiem tra chua dung de chon mo hinh")
    cols = st.columns(6)
    cols[0].metric("Von cuoi ky", f"{metrics['ending_capital']:,.0f}")
    cols[1].metric("Loi nhuan chien luoc", percent(metrics["total_return"]))
    cols[2].metric("Mua va nam giu", percent(metrics["benchmark_return"]))
    cols[3].metric("Sut giam lon nhat", percent(metrics["max_drawdown"]))
    cols[4].metric("Sharpe", f"{metrics['sharpe']:.2f}")
    cols[5].metric("So lan giao dich", str(metrics["transactions"]))

    equity = backtest_data[["strategy_equity", "benchmark_equity"]].rename(columns={
        "strategy_equity": "Chien luoc DSS", "benchmark_equity": "Mua va nam giu",
    })
    st.line_chart(equity, use_container_width=True)
    display = backtest_data[["Close", "probability", "signal", "position", "strategy_equity"]].copy()
    display.columns = ["Gia dong cua", "Xac suat tang", "Tin hieu", "Vi the", "Gia tri danh muc"]
    st.dataframe(display.tail(100), use_container_width=True)
    st.download_button(
        "Tai ket qua backtest CSV", backtest_data.to_csv(index=True).encode("utf-8-sig"),
        f"backtest_{ticker.replace('.', '_')}.csv", "text/csv",
    )
    st.caption("Tin hieu tao sau gia dong cua va chi duoc ap dung tu phien ke tiep. Ket qua da tru phi va do truot gia.")

else:
    st.subheader("Nguon du lieu va gioi han")
    st.markdown(
        """
- Du lieu lich su va gia moi nhat co san duoc tai tu Yahoo Finance qua yfinance.
- yfinance la thu vien ma nguon mo, khong phai API chinh thuc cua Yahoo.
- Du lieu co the cham, thieu hoac bi gian doan tuy tung so giao dich.
- He thong du bao kha nang loi nhuan 5 phien vuot chi phi giao dich, khong du bao gia chinh xac.
- MUA can xac suat tang tu 60% va xu huong ky thuat dong thuan.
- BAN can xac suat tang tu 40% tro xuong va xu huong ky thuat suy yeu.
- GIU la truong hop con lai; khong co nghia la chac chan gia se di ngang.
- Backtest chi dung lenh mua va thoat ve tien mat, khong mo vi the ban khong.
- Khong su dung ket qua nay lam can cu duy nhat de giao dich.

Nguon tham khao:
- https://github.com/ranaroussi/yfinance
- https://help.yahoo.com/kb/SLN2310.html
- https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html
        """
    )
    st.write(f"Nguon dang dung: {metadata['source']}")
