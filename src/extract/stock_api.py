
import yfinance as yf


def fetch_stock_data(ticker, period="1mo", interval="1d"):
    """
    Fetch historical stock market data.

    Args:
        ticker: Stock ticker symbol.
        period: Historical data period.
        interval: Data frequency.
    """

    stock = yf.Ticker(ticker)

    data = stock.history(
        period=period,
        interval=interval
    )

    if data.empty:
        raise ValueError(f"No stock data found for {ticker}")

    return data
