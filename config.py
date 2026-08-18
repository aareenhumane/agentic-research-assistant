import os
from dotenv import load_dotenv

load_dotenv()

# --- API Keys ---
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found. Add it to your .env file.")
if not TAVILY_API_KEY:
    raise ValueError("TAVILY_API_KEY not found. Add it to your .env file.")

# --- Model settings ---
GEMINI_MODEL = "gemma-4-31b-it"  # change to whatever Gemini model you have access to
TEMPERATURE = 0.3

# --- Agent behavior ---
MAX_SEARCH_RESULTS_PER_QUERY = 5   # how many results Tavily returns per search
MAX_RESEARCH_ITERATIONS = 3        # how many planner->research loops before forcing synthesis
MAX_TOTAL_SEARCHES = 8  # hard cap on total search_tool calls per run, regardless of what the LLM wants