
from extract.stock_api import fetch_stock_data


def run_pipeline():
    print("=== Stock Market Data Pipeline ===")

    user_input = input(
        "Enter stock symbols separated by commas: "
    )

    stocks = [
        symbol.strip().upper()
        for symbol in user_input.split(",")
        if symbol.strip()
    ]

    if not stocks:
        print("Please enter at least one stock symbol.")
        return

    for ticker in stocks:

        print(f"\nFetching {ticker}...")

        try:
            data = fetch_stock_data(ticker)

            file_path = f"data/raw/{ticker.replace('.', '_')}.csv"

            data.to_csv(file_path)

            print(f"Records fetched: {len(data)}")
            print(f"Saved to: {file_path}")

        except Exception as error:
            print(f"Failed: {ticker} - {error}")


if __name__ == "__main__":
    run_pipeline()
