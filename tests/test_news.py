
from io import BytesIO

from src.news import (
    fetch_google_news_rss,
    normalize_news_articles,
    resolve_fallback_news,
)


def test_normalize_yahoo_finance_news_shapes():
    articles = normalize_news_articles(
        [
            {
                "content": {
                    "title": "Company reports earnings",
                    "canonicalUrl": {"url": "https://example.com/story"},
                    "provider": {"displayName": "Yahoo Finance"},
                    "pubDate": "2026-12-06T09:00:00Z",
                }
            },
            {
                "title": "Legacy Yahoo headline",
                "link": "https://example.com/legacy",
                "publisher": "Yahoo Finance",
            },
            {"title": "[Removed]", "link": "https://example.com/removed"},
        ]
    )

    assert len(articles) == 2
    assert articles[0]["url"] == "https://example.com/story"
    assert articles[0]["source"] == {"name": "Yahoo Finance"}
    assert articles[1]["title"] == "Legacy Yahoo headline"


def test_fetch_google_news_rss_parses_articles_and_uses_no_api_key(monkeypatch):
    rss = b"""<?xml version="1.0"?>
    <rss><channel><item>
      <title>Market update</title>
      <link>https://example.com/market</link>
      <pubDate>Sun, 06 Dec 2026 09:00:00 GMT</pubDate>
      <source>Example News</source>
    </item></channel></rss>"""
    requested_urls = []

    def fake_urlopen(request, timeout):
        requested_urls.append(request.full_url)
        return BytesIO(rss)

    monkeypatch.setattr("src.news.urlopen", fake_urlopen)

    articles = fetch_google_news_rss("RELIANCE.NS", "Reliance Industries")

    assert len(articles) == 1
    assert articles[0]["title"] == "Market update"
    assert articles[0]["source"] == {"name": "Example News"}
    assert articles[0]["url"] == "https://example.com/market"
    assert "news.google.com/rss/search?" in requested_urls[0]
    assert "Reliance+Industries+NSE+stock" in requested_urls[0]


def test_fallback_prefers_usable_yahoo_news():
    articles, source = resolve_fallback_news(
        [{"title": "Yahoo headline", "link": "https://example.com/yahoo"}],
        "RELIANCE.NS",
        "Reliance Industries",
        google_news_fetcher=lambda *_: [],
    )

    assert source == "Yahoo Finance"
    assert articles[0]["title"] == "Yahoo headline"


def test_fallback_uses_google_rss_when_yahoo_news_is_unusable():
    google_articles = [{"title": "RSS headline", "url": "https://example.com/rss"}]
    requested = []

    def fake_google_news(symbol, company_name):
        requested.append((symbol, company_name))
        return google_articles

    articles, source = resolve_fallback_news(
        [{"title": "Yahoo headline without a link"}],
        "RELIANCE.NS",
        "Reliance Industries",
        google_news_fetcher=fake_google_news,
    )

    assert requested == [("RELIANCE.NS", "Reliance Industries")]
    assert source == "Google News RSS"
    assert articles == google_articles


def test_normalize_yahoo_news_preserves_thumbnail():
    articles = normalize_news_articles(
        [
            {
                "content": {
                    "title": "Reliance reports growth",
                    "canonicalUrl": {"url": "https://example.com/reliance"},
                    "thumbnail": {
                        "resolutions": [
                            {"url": "https://example.com/reliance.jpg"}
                        ]
                    },
                }
            }
        ]
    )

    assert articles[0]["urlToImage"] == "https://example.com/reliance.jpg"


def test_google_rss_extracts_media_thumbnail(monkeypatch):
    rss = b"""<?xml version="1.0"?>
    <rss xmlns:media="http://search.yahoo.com/mrss/">
      <channel><item>
        <title>Banking sector update</title>
        <link>https://example.com/banking</link>
        <media:thumbnail url="https://example.com/banking.jpg"/>
      </item></channel>
    </rss>"""

    monkeypatch.setattr(
        "src.news.urlopen",
        lambda request, timeout: BytesIO(rss),
    )

    articles = fetch_google_news_rss("BANK.NS", "Example Bank")

    assert len(articles) == 1
    assert articles[0]["urlToImage"] == "https://example.com/banking.jpg"


def test_news_articles_without_images_use_none():
    articles = normalize_news_articles(
        [
            {
                "title": "Market update",
                "link": "https://example.com/market",
            }
        ]
    )

    assert articles[0]["urlToImage"] is None
