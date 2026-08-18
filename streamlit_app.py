import streamlit as st
from graph import build_graph
import time

st.set_page_config(page_title="AI Research Agent", page_icon="🔎", layout="centered")

st.title("🔎 AI Research Agent")
st.caption("LangGraph-powered agent: plans, searches, and synthesizes a cited report. Ask follow-ups to dig deeper.")

# --- session state: holds the running conversation ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of {"question": str, "report": str}
if "accumulated_sources" not in st.session_state:
    st.session_state.accumulated_sources = []
if "completed_queries" not in st.session_state:
    st.session_state.completed_queries = []

# --- render prior turns ---
for turn in st.session_state.chat_history:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        st.markdown(turn["report"])

question = st.chat_input("Ask a research question, or a follow-up...")

if question:
    with st.chat_message("user"):
        st.write(question)

    graph = build_graph()

    with st.chat_message("assistant"):
        status_box = st.status("Starting research...", expanded=True)

        def log(msg: str):
            status_box.write(msg)

        # build a short prior-context summary from past turns (not the full reports,
        # to keep prompts lean — just the questions asked so far)
        prior_context = "\n".join(
            f"- Previously asked: \"{t['question']}\"" for t in st.session_state.chat_history
        )

        initial_state = {
            "question": question,
            "prior_context": prior_context,
            "research_plan": [],
            "completed_queries": list(st.session_state.completed_queries),
            "sources": list(st.session_state.accumulated_sources),
            "iteration": 0,
            "needs_more_research": False,
            "total_searches": 0,
            "total_tokens": 0,
            "report": "",
            "verification_notes": "",
            "verified": False,
        }

        final_state = None
        seen_iterations = set()
        start_time = time.time()
        for step in graph.stream(initial_state, stream_mode="values"):
            final_state = step
            iteration = step.get("iteration", 0)
            plan = step.get("research_plan", [])
            num_sources = len(step.get("sources", []))

            if step.get("report"):
                log("✅ Report synthesized.")
            elif plan and iteration not in seen_iterations:
                seen_iterations.add(iteration)
                log(f"🧭 Iteration {iteration} — planned queries:")
                for q in plan:
                    log(f"&nbsp;&nbsp;&nbsp;&nbsp;• {q}")
            elif num_sources > 0:
                log(f"📚 Iteration {iteration}: {num_sources} total sources gathered so far...")

        status_box.update(label="Research complete", state="complete", expanded=False)

        if final_state and final_state.get("report"):
            st.markdown(final_state["report"])

            elapsed = time.time() - start_time
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Time", f"{elapsed:.1f}s")
            m2.metric("Searches run", final_state.get("total_searches", 0))
            m3.metric("Sources used", len(final_state.get("sources", [])))
            m4.metric("Tokens used", final_state.get("total_tokens", 0))

            st.download_button(
                "Download report (Markdown)",
                data=final_state["report"],
                file_name="research_report.md",
                mime="text/markdown",
                key=f"download_{len(st.session_state.chat_history)}",
            )

            if final_state.get("verification_notes"):
                with st.expander("🔍 Verification notes (issues found & fixed)"):
                    st.write(final_state["verification_notes"])

            with st.expander(f"Sources used ({len(final_state.get('sources', []))})"):
                for i, s in enumerate(final_state.get("sources", []), 1):
                    st.markdown(f"**[{i}] [{s['title']}]({s['url']})**  \n_from query: \"{s['query']}\"_")

            # persist this turn + accumulated research state for the next follow-up
            st.session_state.chat_history.append({"question": question, "report": final_state["report"]})
            # cap carried-forward sources so multi-turn conversations don't
            # balloon prompt size (and LLM call count/latency) each round
            all_sources = final_state.get("sources", [])
            st.session_state.accumulated_sources = all_sources[-15:]
            st.session_state.completed_queries = final_state.get("completed_queries", [])
        else:
            st.error("No report was generated. Check the logs above for issues.")