"""Configuration for AWS Cost Analyser Agent."""
import os
from datetime import datetime, timedelta, timezone

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed yet; env vars must be set externally

# AWS credentials and region
AWS_REGION = os.getenv("AWS_DEFAULT_REGION", "us-east-1")
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
AWS_SESSION_TOKEN = os.getenv("AWS_SESSION_TOKEN")

# Date ranges for cost analysis
_today = datetime.now(timezone.utc)
LAST_30_DAYS_START = (_today - timedelta(days=30)).strftime("%Y-%m-%d")
PREV_30_DAYS_START = (_today - timedelta(days=60)).strftime("%Y-%m-%d")
PREV_30_DAYS_END = (_today - timedelta(days=30)).strftime("%Y-%m-%d")
TODAY_STR = _today.strftime("%Y-%m-%d")
NEXT_30_DAYS_END = (_today + timedelta(days=30)).strftime("%Y-%m-%d")

# ── Provider selection ────────────────────────────────────────────────────────
# Set exactly one to true; Anthropic is the default if none are set.
USE_ANTHROPIC = os.getenv("USE_ANTHROPIC", "true").lower() == "true"
USE_GROQ      = os.getenv("USE_GROQ",      "false").lower() == "true"
USE_GEMINI    = os.getenv("USE_GEMINI",    "false").lower() == "true"

# ── API keys ──────────────────────────────────────────────────────────────────
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
GROQ_API_KEY      = os.getenv("GROQ_API_KEY")
GEMINI_API_KEY    = os.getenv("GEMINI_API_KEY")

# ── Models (override via env) ─────────────────────────────────────────────────
CLAUDE_MODEL  = os.getenv("CLAUDE_MODEL",  "claude-sonnet-4-6")
GROQ_MODEL    = os.getenv("GROQ_MODEL",    "llama-3.3-70b-versatile")
GEMINI_MODEL  = os.getenv("GEMINI_MODEL",  "gemini-2.0-flash")

# ── Active provider (first true wins: Groq > Gemini > Anthropic) ──────────────
def _resolve_provider() -> str:
    if USE_GROQ:
        return "groq"
    if USE_GEMINI:
        return "gemini"
    return "anthropic"

ACTIVE_PROVIDER = _resolve_provider()

# Convenience: active model and API key for the chosen provider
ACTIVE_MODEL = {"anthropic": CLAUDE_MODEL, "groq": GROQ_MODEL, "gemini": GEMINI_MODEL}[ACTIVE_PROVIDER]
ACTIVE_API_KEY = {"anthropic": ANTHROPIC_API_KEY, "groq": GROQ_API_KEY, "gemini": GEMINI_API_KEY}[ACTIVE_PROVIDER]

# Currency conversion
USD_TO_INR = 84.0

# Max agentic loop iterations to prevent runaway calls
MAX_AGENT_ITERATIONS = 20

# Required IAM permissions for this agent to function
REQUIRED_IAM_PERMISSIONS = [
    "ce:GetCostAndUsage",
    "ce:GetCostForecast",
    "ce:GetRightsizingRecommendation",
    "ce:GetSavingsPlansPurchaseRecommendation",
    "ce:GetReservationPurchaseRecommendation",
    "support:DescribeTrustedAdvisorChecks",
    "support:DescribeTrustedAdvisorCheckResult",
    "compute-optimizer:GetEC2InstanceRecommendations",
    "compute-optimizer:GetLambdaFunctionRecommendations",
    "compute-optimizer:GetEBSVolumeRecommendations",
    "trustedadvisor:DescribeChecks",
    "trustedadvisor:DescribeCheckSummaries",
    "sts:GetCallerIdentity",
]
