import time
import json
import statistics
from datetime import datetime

from graph import build_graph

TEST_QUESTIONS = [
    "What are the environmental trade-offs of lithium-ion vs solid-state EV batteries?",
    "How is AI regulation evolving in the EU vs the US?",
    "What are the main causes of coral reef bleaching?",
    "What are the health effects of intermittent fasting according to recent research?",
    "How do quantum computers threaten current encryption standards?",
    "What is causing the global shortage of skilled semiconductor workers?",
    "What are the arguments for and against universal basic income?",
    "How effective are current carbon capture technologies at scale?",
]

def _print_progress(current: int, total: int, question: str):
    """Simple in-place progress bar, no extra dependency needed."""
    bar_length = 30
    filled = int(bar_length * current / total)
    bar = "█" * filled + "░" * (bar_length - filled)
    pct = int(100 * current / total)
    short_q = question if len(question) <= 40 else question[:37] + "..."
    print(f"\r[{bar}] {pct}% ({current}/{total}) — {short_q}", end="", flush=True)

def run_single(question: str) -> dict:
    graph = build_graph()

    initial_state = {
        "question": question,
        "prior_context": "",
        "research_plan": [],
        "completed_queries": [],
        "sources": [],
        "iteration": 0,
        "needs_more_research": False,
        "total_searches": 0,
        "total_tokens": 0,
        "report": "",
        "verification_notes": "",
        "verified": False,
    }

    start = time.time()
    final_state = graph.invoke(initial_state)
    elapsed = time.time() - start

    return {
        "question": question,
        "elapsed_seconds": round(elapsed, 2),
        "iterations": final_state.get("iteration", 0),
        "searches_run": final_state.get("total_searches", 0),
        "sources_gathered": len(final_state.get("sources", [])),
        "tokens_used": final_state.get("total_tokens", 0),
        "verification_flagged_issue": bool(final_state.get("verification_notes")),
        "report_length_chars": len(final_state.get("report", "")),
        "report_generated": bool(final_state.get("report")),
    }


def summarize(results: list[dict]) -> dict:
    successful = [r for r in results if r.get("report_generated")]

    def stats(key):
        values = [r[key] for r in successful]
        if not values:
            return {"avg": 0, "min": 0, "max": 0, "stdev": 0}
        return {
            "avg": round(statistics.mean(values), 2),
            "min": round(min(values), 2),
            "max": round(max(values), 2),
            "stdev": round(statistics.stdev(values), 2) if len(values) > 1 else 0,
        }

    catch_count = sum(1 for r in successful if r["verification_flagged_issue"])

    return {
        "total_runs": len(results),
        "successful_runs": len(successful),
        "success_rate": round(len(successful) / len(results), 2) if results else 0,
        "elapsed_seconds": stats("elapsed_seconds"),
        "iterations": stats("iterations"),
        "searches_run": stats("searches_run"),
        "sources_gathered": stats("sources_gathered"),
        "tokens_used": stats("tokens_used"),
        "report_length_chars": stats("report_length_chars"),
        "verification_catch_rate": round(catch_count / len(successful), 2) if successful else 0,
        "verification_catch_count": catch_count,
        "verification_note": (
            "WARNING: 0 issues flagged across all runs — worth manually spot-checking "
            "a report to confirm the verifier is actually running, not silently no-oping."
            if successful and catch_count == 0 else
            "Verifier flagged issues in at least one run — appears to be actively checking."
        ),
    }


def print_resume_summary(summary: dict):
    print("\n" + "=" * 50)
    print("RESUME-READY SUMMARY LINE")
    print("=" * 50)
    print(
        f"Built an agentic research pipeline achieving a "
        f"{summary['success_rate'] * 100:.0f}% success rate across "
        f"{summary['total_runs']} test queries, averaging "
        f"{summary['elapsed_seconds']['avg']}s latency "
        f"({summary['elapsed_seconds']['min']}-{summary['elapsed_seconds']['max']}s range), "
        f"{summary['sources_gathered']['avg']} sources per query across "
        f"{summary['searches_run']['avg']} searches, with a "
        f"{summary['verification_catch_rate'] * 100:.0f}% citation self-correction rate."
    )


def main():
    print(f"Running eval on {len(TEST_QUESTIONS)} questions...\n")
    results = []

    total = len(TEST_QUESTIONS)
    for i, question in enumerate(TEST_QUESTIONS, 1):
        _print_progress(i - 1, total, question)  # show state before starting this one
        try:
            result = run_single(question)
        except Exception as e:
            result = {
                "question": question,
                "error": str(e),
                "report_generated": False,
            }
        results.append(result)
        _print_progress(i, total, question)  # update after finishing

        status = f"done in {result.get('elapsed_seconds', '?')}s" if result.get("report_generated") else f"FAILED: {result.get('error', 'unknown')}"
        print(f"\n    → {status}\n")

        # save progress after every question, so a crash/shutdown doesn't lose completed work
        with open("eval_results_partial.json", "w") as f:
            json.dump(
                {"run_timestamp": datetime.now().isoformat(), "per_question_results": results},
                f,
                indent=2,
            )

    summary = summarize(results)

    print("=" * 50)
    print("SUMMARY")
    print("=" * 50)
    print(json.dumps(summary, indent=2))

    print_resume_summary(summary)

    output = {
        "run_timestamp": datetime.now().isoformat(),
        "summary": summary,
        "per_question_results": results,
    }
    filename = f"eval_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(filename, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nFull results saved to {filename}")


if __name__ == "__main__":
    main()