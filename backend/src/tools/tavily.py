from typing_extensions import List, Literal, Annotated

from requests.exceptions import RequestException

from tavily import TavilyClient
from tavily.errors import (
    BadRequestError, 
    ForbiddenError,
    InvalidAPIKeyError,
    MissingAPIKeyError,
    TimeoutError as TavilyTimeout,
    UsageLimitExceededError,
)

from langchain.tools import tool, InjectedToolArg

from src.utils.search_utils import deduplicate_search_results, process_search_results, format_search_output

tavily_client = TavilyClient()

class SearchError(Exception):
    """Search failure with a message safe for the agent."""

    def __init__(self, message: str, *, stop: bool = False):
        super().__init__(message)
        self.stop = stop


def tavily_search_multiple(
        search_queries: List[str],
        max_results: int = 3,
        topic: Literal["general", "news", "finance"] = "general",
        include_raw_content: bool = True,
) -> List[dict]:
    """Perform search using Tavily API for multiple queries.
    
    Args:
        search_queries: List of search queries to execute
        max_results: Maximum number of results per query
        topic: Topic filter for search results
        include_raw_content: Whether to include raw webpage content

    Returns: 
        List of search result dictionaries
    """

    search_docs = []
    for query in search_queries:
        try:
            result = tavily_client.search(
                query,
                max_results=max_results,
                include_raw_content=include_raw_content,
                topic=topic,
                timeout=15,
            )

        except(
            InvalidAPIKeyError,
            MissingAPIKeyError,
            ForbiddenError,
            UsageLimitExceededError
        ) as exc:
            raise SearchError(
                "Tavily access or quota unavailable.",
                stop=True
            ) from exc

        except BadRequestError as exc:
            raise SearchError(
                "Invalid search request. Revise the query."
            ) from exc

        except (
            TavilyTimeout,
            RequestException,
        ) as exc:
            raise SearchError(
                "Search request failed. No results for this attempt."
            ) from exc

        search_docs.append(result)

    return search_docs

@tool(parse_docstring=True)
def tavily_search(
    query: str,
    max_results: Annotated[int, InjectedToolArg] = 3,
    topic: Annotated[Literal["general", "news", "finance"], InjectedToolArg] = "general",
) -> str:
    """Fetch results from Tavily search API with content summarization.
    
    Args: 
        query: A single search query to execute
        max_results: Maximum number of results to return
        topic: Topic to filter results by ('general', 'news', 'finance')

    Returns:
        Formatted string of search results with summaries
    """

    search_results = tavily_search_multiple(
        [query],
        max_results=max_results,
        topic=topic,
        include_raw_content=True,
    )

    unique_results = deduplicate_search_results(search_results)

    summarized_results = process_search_results(unique_results)

    return format_search_output(summarized_results)