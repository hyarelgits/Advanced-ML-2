"""Current-news collector and cautious sentiment gate. NOT historical news training."""
from datetime import datetime, timezone
from urllib.parse import urlencode
import calendar
import feedparser
import requests
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Queries cover the four traded markets and global macro context.
SEARCHES = {
    "nifty": ["NIFTY 50 India stock market", "India RBI inflation FII DII", "US S&P 500 Nasdaq Fed", "Europe DAX FTSE markets", "Asia Nikkei Hang Seng markets", "Brent crude USD INR India"],
    "sensex": ["BSE Sensex Indian equities", "India RBI inflation FII DII", "US S&P 500 Nasdaq Fed", "Europe DAX FTSE markets", "Asia Nikkei Hang Seng markets", "Brent crude USD INR India"],
    "wti": ["WTI crude oil futures supply demand", "OPEC crude oil inventories EIA", "US dollar Fed oil demand", "Europe oil energy markets", "China Asia crude oil demand", "geopolitics oil supply"],
    "natural_gas": ["US natural gas futures Henry Hub", "EIA natural gas storage weather", "LNG exports Europe gas demand", "Asia LNG gas demand", "US natural gas production", "geopolitics natural gas supply"],
}


def collect_news(asset, hours=24):
    """Return only articles whose publication timestamp is not in the future and is recent."""
    now = datetime.now(timezone.utc).timestamp()
    analyzer = SentimentIntensityAnalyzer()
    articles, seen, errors = [], set(), []
    for category, query in enumerate(SEARCHES[asset]):
        params = urlencode({"q": query + " when:1d", "hl": "en-US", "gl": "US", "ceid": "US:en"})
        url = "https://news.google.com/rss/search?" + params
        try:
            response = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (compatible; ResearchBot/1.0)"}, timeout=15)
            response.raise_for_status()
            feed = feedparser.parse(response.content)
            for item in feed.entries[:20]:
                published = item.get("published_parsed")
                if not published:
                    continue  # No reliable timestamp: exclude from prediction.
                timestamp = calendar.timegm(published)
                if not 0 <= now - timestamp <= hours * 3600:
                    continue  # Exclude future or stale articles.
                title = item.get("title", "").strip()
                key = title.lower()
                if not title or key in seen:
                    continue
                seen.add(key)
                articles.append({"headline": title, "published_utc": datetime.fromtimestamp(timestamp, timezone.utc).isoformat(),
                                 "category": "asset" if category < 2 else "global", "sentiment": round(analyzer.polarity_scores(title)["compound"], 4),
                                 "source": item.get("source", {}).get("title", "unknown") if isinstance(item.get("source", {}), dict) else "unknown"})
        except (requests.RequestException, ValueError) as exc:
            errors.append(f"{query}: {exc}")
    # Sentiment is headline tone, NOT an asset return forecast. Save as context only.
    asset_scores = [a["sentiment"] for a in articles if a["category"] == "asset"]
    global_scores = [a["sentiment"] for a in articles if a["category"] == "global"]
    return {"articles": articles, "asset_headlines": len(asset_scores), "global_headlines": len(global_scores),
            "asset_tone": round(sum(asset_scores)/len(asset_scores), 3) if asset_scores else None,
            "global_tone": round(sum(global_scores)/len(global_scores), 3) if global_scores else None,
            "errors": errors}
