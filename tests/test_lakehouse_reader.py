from src import lakehouse_reader


def test_news_failure_does_not_discard_yahoo_metadata(monkeypatch):
    class FakeTicker:
        info = {
            "longName": "Reliance Industries Limited",
            "currentPrice": 1341.6,
            "marketCap": 18_155_164_401_664,
        }

        @property
        def news(self):
            raise RuntimeError("Yahoo news endpoint is unavailable")

    monkeypatch.setattr(lakehouse_reader.yf, "Ticker", lambda symbol: FakeTicker())

    info, news = lakehouse_reader.get_stock_metadata("RELIANCE_TEST.NS")

    assert info["currentPrice"] == 1341.6
    assert info["marketCap"] == 18_155_164_401_664
    assert news == []


def test_metadata_failure_does_not_discard_yahoo_news(monkeypatch):
    class FakeTicker:
        @property
        def info(self):
            raise RuntimeError("Yahoo metadata endpoint is unavailable")

        news = [{"title": "Company update"}]

    monkeypatch.setattr(lakehouse_reader.yf, "Ticker", lambda symbol: FakeTicker())

    info, news = lakehouse_reader.get_stock_metadata("TCS_TEST.NS")

    assert info["longName"] == "TCS_TEST.NS"
    assert news == [{"title": "Company update"}]
