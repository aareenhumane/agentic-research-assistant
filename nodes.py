import json
import re
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import asyncio
from langchain_core.tools import tool
from tools import web_search, web_search_async, web_search_with_retry, extract_content
from config import GEMINI_MODEL, TEMPERATURE, MAX_RESEARCH_ITERATIONS, MAX_TOTAL_SEARCHES
import time as _time

llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=TEMPERATURE)

def _invoke_with_retry(model, messages, max_retries=3, base_delay=5):
    """
    Call the LLM with retry-on-failure, since TPM throttling can manifest
    as dropped connections rather than clean rate-limit errors.
    """
    for attempt in range(max_retries):
        try:
            return model.invoke(messages)
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            wait = base_delay * (2 ** attempt)
            print(f"[retry] LLM call failed ({e}), retrying in {wait}s...")
            _time.sleep(wait)

def _get_text(response) -> str:
    """
    Safely extract plain text from an LLM response, whether .content is a
    plain string or a list of content blocks (e.g. thinking + text blocks
    from thinking-enabled models).
    """
    content = response.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return str(content)

def _track_tokens(response) -> int:
    """Extract total token usage from a Gemini response, if available."""
    usage = getattr(response, "usage_metadata", None)
    if usage:
        return usage.get("total_tokens", 0)
    return 0

def _extract_json(text: str) -> str:
    """
    Pull a JSON object/array out of an LLM response, even if it's
    wrapped in markdown fences or has stray text around it.
    """
    text = text.strip()
    text = re.sub(r"^```(json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()

    # fallback: grab the first {...} or [...] block if extra text remains
    match = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
    return match.group(1) if match else text


def _safe_json_parse(text: str, fallback):
    """Parse LLM JSON output, returning `fallback` if parsing fails."""
    try:
        return json.loads(_extract_json(text))
    except (json.JSONDecodeError, AttributeError):
        return fallback


# --- shared mutable collector for the current run's search results ---
# search_tool itself only returns a text summary to the LLM (that's the tool-calling
# contract), but research_node needs the full structured Source objects too — so the
# tool stashes them here as a side effect, and research_node reads them back out.
_collected_sources: list[dict] = []


@tool
def search_tool(query: str) -> str:
    """Search the web for information relevant to the given query."""
    results = web_search_with_retry(query)
    _collected_sources.extend(results)
    return "\n".join(f"- {r['title']}: {r['content'][:150]}" for r in results) or "No results found."


llm_with_tools = llm.bind_tools([search_tool])


def planner_node(state: dict) -> dict:
    """
    Agentic tool-calling loop: the LLM decides which queries to search
    (calling search_tool as many times as it wants) and when it has enough
    information, bounded by MAX_TOTAL_SEARCHES as a hard safety cap.
    """
    global _collected_sources
    _collected_sources = []  # reset collector for this planning round

    question = state["question"]
    completed = state.get("completed_queries", [])
    prior_sources = state.get("sources", [])
    total_searches = state.get("total_searches", 0)
    remaining_budget = max(0, MAX_TOTAL_SEARCHES - total_searches)

    if remaining_budget == 0:
        # budget exhausted — force synthesis regardless of what the LLM wants
        return {"needs_more_research": False, "sources": [], "research_plan": []}

    findings_summary = "\n\n".join(
        f"- {s['title']}: {s['content'][:200]}" for s in prior_sources[-10:]
    ) or "No research done yet."

    prior_context = state.get("prior_context", "")
    context_block = f"\nPrior conversation context:\n{prior_context}\n" if prior_context else ""

    system_prompt = f"""You are a research agent investigating this question:
{question}
{context_block}
Queries already run: {completed}
Recent findings so far:
{findings_summary}

You have a budget of {remaining_budget} more searches for this round. If the prior
context and existing findings already answer this question well, you may call
search_tool zero times. Otherwise call it for any NEW queries (not duplicates of
ones already run) you need to answer the question thoroughly. Once you've gathered
enough information, respond with a plain text message (no more tool calls) confirming
research is sufficient.
"""

    messages = [HumanMessage(content=system_prompt)]
    searches_this_round = 0
    tokens_this_round = 0

    while searches_this_round < remaining_budget:
        response = _invoke_with_retry(llm_with_tools, messages)
        tokens_this_round += _track_tokens(response)
        tool_calls = getattr(response, "tool_calls", None) or []

        if not tool_calls:
            # LLM decided it's done — no more tool calls requested
            break

        messages.append(response)
        for call in tool_calls:
            if searches_this_round >= remaining_budget:
                break  # hit the hard cap mid-round — stop issuing more searches
            query = call["args"].get("query", "")
            completed.append(query)
            result_text = search_tool.invoke(call["args"])
            searches_this_round += 1
            messages.append(ToolMessage(content=result_text, tool_call_id=call["id"]))

    new_total = total_searches + searches_this_round
    iteration = state.get("iteration", 0) + 1

    return {
        "sources": list(_collected_sources),   # merged via operator.add
        "completed_queries": completed,
        "total_searches": new_total,
        "iteration": iteration,
        "needs_more_research": False,  # the loop above already ran until the LLM was satisfied or budget ran out
        "research_plan": [],
        "total_tokens": state.get("total_tokens", 0) + tokens_this_round,
    }


async def _run_queries_parallel(queries: list[str]) -> list[dict]:
    """Run all queries concurrently instead of one-by-one."""
    results_lists = await asyncio.gather(*(web_search_async(q) for q in queries))
    flattened = []
    for results in results_lists:
        flattened.extend(results)
    return flattened


# def research_node(state: dict) -> dict:
#     """
#     Execute all queries in the current research plan CONCURRENTLY, dedupe
#     against sources already gathered, and fetch full-page content for the
#     top few new results so the synthesizer has more than a snippet to work with.
#     """
#     queries = state.get("research_plan", [])
#     completed = state.get("completed_queries", [])
#     existing_sources = state.get("sources", [])
#     seen_urls = {s["url"] for s in existing_sources}

#     all_results = asyncio.run(_run_queries_parallel(queries))
#     completed.extend(queries)

#     new_results = []
#     for result in all_results:
#         if result["url"] in seen_urls:
#             continue  # skip duplicate — already have this source
#         seen_urls.add(result["url"])
#         new_results.append(result)

#     # Fetch full-page content for the top few new sources — same cap as before,
#     # so Tavily credit usage per round is unchanged.
#     top_urls = [r["url"] for r in new_results[:5]]
#     full_content = extract_content(top_urls)
#     for result in new_results:
#         if result["url"] in full_content:
#             result["content"] = full_content[result["url"]]

#     return {
#         "sources": new_results,
#         "completed_queries": completed,
#         "research_plan": [],
#     }


def synthesizer_node(state: dict) -> dict:
    """
    Write the final report in two passes:
    1. Generate an outline (section titles + which sources are relevant to each)
    2. Write each section using only its assigned sources, then assemble.
    This produces more coherent, less repetitive reports than one big pass,
    and lets each section's prompt include recency/contradiction handling.
    """
    question = state["question"]
    sources = state.get("sources", [])
    sources = sources[-15:]  # cap to most recent 30 — keeps outline/section/verification prompts bounded

    prior_context = state.get("prior_context", "")
    context_note = f"\n\nNote: this question is a follow-up in an ongoing conversation. Prior context:\n{prior_context}" if prior_context else ""
    tokens_used = 0

    numbered_sources = "\n\n".join(
        f"[{i+1}] {s['title']} ({s['url']})"
        f"{' — published ' + s['published_date'] if s.get('published_date') else ''}\n"
        f"{s['content'][:250]}"
        for i, s in enumerate(sources)
    )

    # --- Pass 1: outline ---
    outline_prompt = f"""You are a research analyst planning a report structure.

Research question: {question}{context_note}

Available sources:
{numbered_sources}

Propose 3-4 report sections that together fully answer the question.
For each section, list which source numbers (from the list above) are relevant to it.

Respond ONLY with a JSON array like:
[{{"section_title": "...", "source_numbers": [1, 3, 4]}}, ...]
"""
    outline_response = _invoke_with_retry(llm, [HumanMessage(content=outline_prompt)])
    tokens_used += _track_tokens(outline_response)
    outline = _safe_json_parse(_get_text(outline_response), fallback=None)

    if not isinstance(outline, list) or not outline:
        # fallback: single-pass synthesis if outline generation fails
        fallback_prompt = f"""Write a structured Markdown report answering this
research question, using ONLY the sources below, with inline citations [1], [2], etc.
and a "Sources" section at the end.

Research question: {question}

Sources:
{numbered_sources}
"""
        response = _invoke_with_retry(llm, [HumanMessage(content=fallback_prompt)])
        tokens_used += _track_tokens(response)
        return {"report": _get_text(response), "total_tokens": state.get("total_tokens", 0) + tokens_used}

    # --- Pass 2: write each section using only its assigned sources ---
    section_texts = []
    for section in outline:
        title = section.get("section_title", "Untitled Section")
        nums = section.get("source_numbers", [])
        section_sources = "\n\n".join(
            f"[{n}] {sources[n-1]['title']} ({sources[n-1]['url']})"
            f"{' — published ' + sources[n-1]['published_date'] if sources[n-1].get('published_date') else ''}\n"
            f"{sources[n-1]['content'][:250]}"
            for n in nums
            if 0 < n <= len(sources)
        )

        section_prompt = f"""Write the "{title}" section of a research report on:
{question}

Use ONLY the sources below. Cite inline using [n] matching the source numbers shown.
If sources disagree with each other, explicitly note the disagreement rather than
picking one silently. If a source appears outdated relative to others, note that too.

Sources for this section:
{section_sources}

Write 1-3 paragraphs in Markdown. Do not include a heading — just the body text.
"""
        section_response = _invoke_with_retry(llm, [HumanMessage(content=section_prompt)])
        tokens_used += _track_tokens(section_response)
        section_texts.append(f"## {title}\n\n{_get_text(section_response)}")

    # --- Assemble final report ---
    sources_list = "\n".join(
        f"[{i+1}] {s['title']} — {s['url']}"
        for i, s in enumerate(sources)
    )
    report = (
        f"# Research Report: {question}\n\n"
        + "\n\n".join(section_texts)
        + f"\n\n## Sources\n\n{sources_list}"
    )

    return {"report": report, "total_tokens": state.get("total_tokens", 0) + tokens_used}

def verifier_node(state: dict) -> dict:
    """
    Check the drafted report's citations against the actual source content.
    Flags unsupported claims or citation mismatches, and does ONE revision
    pass if issues are found. This is an LLM-only quality check — no new
    searches, so no Tavily cost.
    """
    report = state.get("report", "")
    sources = state.get("sources", [])

    numbered_sources = "\n\n".join(
        f"[{i+1}] {s['title']}\n{s['content'][:250]}"
        for i, s in enumerate(sources)
    )

    check_prompt = f"""You are a fact-checking editor. Review this report against
its cited sources. Check whether each [n] citation actually supports the claim
it's attached to, and whether any claims are unsupported by the sources at all.

Report:
{report}

Sources:
{numbered_sources}

Respond ONLY with a JSON object:
{{"issues_found": true/false, "notes": "brief description of any mismatched or unsupported claims, or empty string if none"}}
"""
    response = _invoke_with_retry(llm, [HumanMessage(content=check_prompt)])
    tokens_used = _track_tokens(response)
    result = _safe_json_parse(
        _get_text(response),
        fallback={"issues_found": False, "notes": ""},
    )
    if not isinstance(result, dict):
        result = {"issues_found": False, "notes": ""}

    issues_found = result.get("issues_found", False)
    notes = result.get("notes", "")

    # only revise once — if this is already a post-revision check, stop here
    already_verified = state.get("verified", False)
    if not issues_found or already_verified:
        return {
            "verification_notes": notes,
            "verified": True,
            "total_tokens": state.get("total_tokens", 0) + tokens_used,
        }

    # --- one revision pass, fixing the flagged issues ---
    revise_prompt = f"""Revise this research report to fix the issues below.
Keep the same overall structure and Markdown formatting. Only fix citation
mismatches or unsupported claims — do not rewrite unaffected sections.

Issues to fix:
{notes}

Original report:
{report}

Sources (for reference):
{numbered_sources}
"""
    revised_response = _invoke_with_retry(llm, [HumanMessage(content=revise_prompt)])
    tokens_used += _track_tokens(revised_response)
    return {
        "report": _get_text(revised_response),
        "verification_notes": notes,
        "verified": True,
        "total_tokens": state.get("total_tokens", 0) + tokens_used,
    }