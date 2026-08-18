from tavily import TavilyClient
from config import TAVILY_API_KEY, MAX_SEARCH_RESULTS_PER_QUERY
import asyncio
import time as _time

_client = TavilyClient(api_key=TAVILY_API_KEY)


def web_search_with_retry(query: str, max_retries: int = 3, base_delay: int = 5) -> list[dict]:
    """
    web_search wrapped with retry-on-failure, since Tavily connections can
    drop under load the same way LLM calls can.
    """
    for attempt in range(max_retries):
        try:
            return web_search(query)
        except Exception as e:
            if attempt == max_retries - 1:
                print(f"[retry] Tavily search failed after {max_retries} attempts: {e}")
                return []  # fail gracefully — return no results rather than crashing the whole run
            wait = base_delay * (2 ** attempt)
            print(f"[retry] Tavily search failed ({e}), retrying in {wait}s...")
            _time.sleep(wait)

def web_search(query: str) -> list[dict]:
    """
    Run a web search for the given query and return structured results.

    Each result dict matches the Source TypedDict shape:
    {url, title, content, query}
    """
    response = _client.search(
        query=query,
        max_results=MAX_SEARCH_RESULTS_PER_QUERY,
        search_depth="basic",  # 1 credit/call instead of 2 — conserves your quota
    )

    results = []
    for item in response.get("results", []):
        results.append({
            "url": item.get("url", ""),
            "title": item.get("title", ""),
            "content": item.get("content", ""),
            "query": query,
            "published_date": item.get("published_date", ""),
        })
    return results

async def web_search_async(query: str) -> list[dict]:
    """Async wrapper around web_search, run in a thread since TavilyClient is sync."""
    return await asyncio.to_thread(web_search, query)

def extract_content(urls: list[str]) -> dict[str, str]:
    """
    Fetch full page content for a list of URLs (replaces short search snippets
    with the actual article text for higher-quality synthesis).

    Returns a dict mapping url -> full extracted text. URLs that fail to
    extract are simply omitted (caller should fall back to the snippet).

    Costs 1 Tavily credit per URL, so only call this on a small, top-priority
    subset of sources, not the whole list.
    """
    if not urls:
        return {}

    try:
        response = _client.extract(urls=urls)
    except Exception:
        return {}

    extracted = {}
    for item in response.get("results", []):
        url = item.get("url", "")
        raw_content = item.get("raw_content", "")
        if url and raw_content:
            extracted[url] = raw_content
    return extracted