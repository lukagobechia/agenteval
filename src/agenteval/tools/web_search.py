import httpx

TAVILY_URL = "https://api.tavily.com/search"


def tavily_search(query: str, api_key: str, max_results: int = 3) -> list[dict]:
    if not api_key:
        return []
    response = httpx.post(
        TAVILY_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        json={"query": query, "max_results": max_results},
        timeout=20,
    )
    response.raise_for_status()
    return [
        {"source": r.get("url", ""), "text": r.get("content", "")}
        for r in response.json().get("results", [])
    ]