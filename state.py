from typing import TypedDict, Annotated
import operator


class Source(TypedDict):
    """A single piece of evidence gathered from a search."""
    url: str
    title: str
    content: str
    query: str  # the search query that found this source
    published_date: str # ISO date string if available, else ""


class AgentState(TypedDict):
    # --- input ---
    question: str  # the original research question
    prior_context: str  # brief summary of previous Q&A turns in this session, empty on first turn

    # --- planning ---
    research_plan: list[str]        # list of sub-questions/search queries to investigate
    completed_queries: list[str]    # queries already searched, to avoid repeats

    # --- research findings ---
    # `operator.add` lets multiple nodes append to this list across loop iterations
    # instead of overwriting it, so findings accumulate over the whole run.
    sources: Annotated[list[Source], operator.add]

    # --- control flow ---
    iteration: int          # how many research loops have run so far
    needs_more_research: bool  # set by the planner/reflection step to decide whether to loop again
    total_searches: int  # running count of search_tool calls made this run, enforced against MAX_TOTAL_SEARCHES
    total_tokens: int  # running count of LLM tokens used this run

    # --- output ---
    report: str  # final synthesized report with citations
    verification_notes: str  # issues found during verification (empty if none)
    verified: bool            # whether verification has already run once