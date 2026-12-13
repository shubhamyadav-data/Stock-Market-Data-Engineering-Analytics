
"""News-feed helpers for Yahoo Finance and Google News RSS."""

from collections.abc import Callable
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
import logging
from urllib.parse import quote_plus
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

logger = logging.getLogger(__name__)

MEDIA_NS = "http://search.yahoo.com/mrss/"


class _ImageParser(HTMLParser):
    """Extract the first image URL from an HTML fragment."""

    def __init__(self):
        super().__init__()
        self.image_url = None

    def handle_starttag(self, tag, attrs):
        if tag.lower() == "img" and not self.image_url:
            attributes = dict(attrs)
            self.image_url = attributes.get("src") or attributes.get("data-src")


def _extract_image_url(*records) -> str | None:
    """Find an available image URL across common news-provider shapes."""
    for record in records:
        if not isinstance(record, dict):
            continue

        for key in ("urlToImage", "image", "imageUrl"):
            value = record.get(key)
            if isinstance(value, str) and value.startswith(("https://", "http://")):
                return value

        for key in ("thumbnail", "images"):
            value = record.get(key)
            candidates = value if isinstance(value, list) else [value]

            for candidate in candidates:
                if isinstance(candidate, str):
                    image_url = candidate
                elif isinstance(candidate, dict):
                    image_url = candidate.get("url")
                    if not image_url:
                        resolutions = candidate.get("resolutions") or []
                        image_url = next(
                            (
                                item.get("url")
                                for item in resolutions
                                if isinstance(item, dict) and item.get("url")
                            ),
                            None,
                        )
                else:
                    image_url = None

                if isinstance(image_url, str) and image_url.startswith(
                    ("https://", "http://")
                ):
                    return image_url

    return None


def normalize_news_articles(articles: list[dict] | None) -> list[dict]:
    """Normalize Yahoo Finance article shapes for the dashboard."""
    normalized = []

    for item in articles or []:
        if not isinstance(item, dict):
            continue

        content = item.get("content")
        record = content if isinstance(content, dict) else item

        title = str(record.get("title") or item.get("title") or "").strip()
        if not title or title == "[Removed]":
            continue

        canonical_url = record.get("canonicalUrl") or item.get("canonicalUrl")
        if isinstance(canonical_url, dict):
            canonical_url = canonical_url.get("url")

        url = (
            record.get("url")
            or record.get("link")
            or canonical_url
            or item.get("url")
            or item.get("link")
        )
        if not url:
            continue

        source = record.get("source") or item.get("source")
        publisher = source.get("name") if isinstance(source, dict) else source

        provider = record.get("provider") or item.get("provider")
        if isinstance(provider, dict):
            publisher = publisher or provider.get("displayName")

        publisher = (
            publisher
            or record.get("publisher")
            or item.get("publisher")
            or "Yahoo Finance"
        )

        published_at = (
            record.get("publishedAt")
            or record.get("published_at")
            or record.get("pubDate")
            or item.get("publishedAt")
            or item.get("published_at")
            or item.get("pubDate")
        )

        provider_time = (
            record.get("providerPublishTime")
            or item.get("providerPublishTime")
        )
        if not published_at and isinstance(provider_time, (int, float)):
            published_at = datetime.fromtimestamp(
                provider_time, timezone.utc
            ).isoformat()

        normalized.append(
            {
                "title": title,
                "description": (
                    record.get("description")
                    or item.get("description")
                    or ""
                ),
                "url": url,
                "link": url,
                "urlToImage": _extract_image_url(record, item),
                "source": {"name": str(publisher)},
                "publisher": str(publisher),
                "publishedAt": str(published_at or ""),
            }
        )

    return normalized


def fetch_google_news_rss(
    symbol: str,
    company_name: str | None = None,
    limit: int = 12,
    timeout: int = 6,
) -> list[dict]:
    """Fetch recent stock news from Google News RSS without an API key."""
    base_name = (company_name or symbol.removesuffix(".NS")).strip()
    query = quote_plus(f"{base_name} NSE stock")
    url = (
        f"https://news.google.com/rss/search?q={query}"
        "&hl=en-IN&gl=IN&ceid=IN:en"
    )
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    items = []

    try:
        with urlopen(request, timeout=timeout) as response:
            root = ET.fromstring(response.read())
    except (OSError, ET.ParseError, ValueError) as exc:
        logger.warning(
            "Google News RSS fallback failed for %s: %s", symbol, exc
        )
        return items

    for node in root.findall("./channel/item")[:limit]:
        title = (node.findtext("title") or "").strip()
        link = (node.findtext("link") or "").strip()

        if not title or not link:
            continue

        publisher_node = node.find("source")
        publisher = (
            (publisher_node.text or "Google News").strip()
            if publisher_node is not None
            else "Google News"
        )

        published_at = (node.findtext("pubDate") or "").strip()
        try:
            parsed_date = parsedate_to_datetime(published_at)
            if parsed_date.tzinfo is None:
                parsed_date = parsed_date.replace(tzinfo=timezone.utc)
            published_at = parsed_date.astimezone(timezone.utc).isoformat()
        except (TypeError, ValueError, OverflowError):
            pass

        image_url = None

        for tag in ("thumbnail", "content"):
            media_nodes = node.findall(f"{{{MEDIA_NS}}}{tag}")
            for media_node in media_nodes:
                candidate = media_node.get("url")
                if candidate and candidate.startswith(("https://", "http://")):
                    image_url = candidate
                    break
            if image_url:
                break

        if not image_url:
            description = node.findtext("description") or ""
            parser = _ImageParser()
            try:
                parser.feed(description)
                image_url = parser.image_url
            except (ValueError, TypeError):
                pass

        items.append(
            {
                "title": title,
                "description": "",
                "url": link,
                "link": link,
                "urlToImage": image_url,
                "source": {"name": publisher},
                "publisher": publisher,
                "publishedAt": published_at,
            }
        )

    return items


def resolve_fallback_news(
    yahoo_articles: list[dict] | None,
    symbol: str,
    company_name: str | None,
    google_news_fetcher: Callable[
        [str, str | None], list[dict]
    ] = fetch_google_news_rss,
) -> tuple[list[dict], str]:
    """Prefer usable Yahoo headlines, then fall back to Google News RSS."""
    normalized_yahoo = normalize_news_articles(yahoo_articles)

    if normalized_yahoo:
        return normalized_yahoo, "Yahoo Finance"

    return google_news_fetcher(symbol, company_name), "Google News RSS"
