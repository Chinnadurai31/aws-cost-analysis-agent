"""AI agent for AWS cost analysis — supports Anthropic, Groq, and Gemini."""
import json
from typing import Any, Dict, List

import anthropic

import tools as aws_tools
from config import (
    ACTIVE_API_KEY,
    ACTIVE_MODEL,
    ACTIVE_PROVIDER,
    ANTHROPIC_API_KEY,
    CLAUDE_MODEL,
    MAX_AGENT_ITERATIONS,
    USD_TO_INR,
)

# ---------------------------------------------------------------------------
# Tool definitions — each maps 1:1 to a function in tools.py
# ---------------------------------------------------------------------------

TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "validate_aws_session",
        "description": "Validate AWS credentials and return the caller identity (account ID, ARN). Call this first.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_cost_and_usage",
        "description": (
            "Retrieve AWS cost and usage grouped by service. "
            "Call twice: once with period='current' (last 30 days) and once with period='previous' "
            "(the 30 days before that) to enable month-over-month comparison."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "period": {
                    "type": "string",
                    "enum": ["current", "previous"],
                    "description": "'current' = last 30 days, 'previous' = the 30 days before that",
                }
            },
            "required": ["period"],
        },
    },
    {
        "name": "get_cost_forecast",
        "description": "Retrieve a 30-day forward cost forecast using the UNBLENDED_COST metric.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_rightsizing_recommendations",
        "description": "Get EC2 rightsizing recommendations from Cost Explorer (downsize/terminate idle instances).",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_savings_plans_recommendations",
        "description": "Get Compute Savings Plans purchase recommendations to reduce on-demand spend.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_reservation_recommendations",
        "description": "Get EC2 Reserved Instance purchase recommendations to reduce on-demand spend.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_trusted_advisor_cost_checks",
        "description": (
            "Get AWS Trusted Advisor cost-optimisation checks. "
            "Requires Business or Enterprise Support plan. Returns access_denied if unavailable."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_compute_optimizer_ec2_recommendations",
        "description": "Get EC2 instance size/type recommendations from AWS Compute Optimizer.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_compute_optimizer_lambda_recommendations",
        "description": "Get Lambda function memory/size recommendations from AWS Compute Optimizer.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_compute_optimizer_ebs_recommendations",
        "description": "Get EBS volume type/size recommendations from AWS Compute Optimizer.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
]

# Maps tool name → Python function
TOOL_FUNCTIONS: Dict[str, Any] = {
    "validate_aws_session": aws_tools.validate_aws_session,
    "get_cost_and_usage": aws_tools.get_cost_and_usage,
    "get_cost_forecast": aws_tools.get_cost_forecast,
    "get_rightsizing_recommendations": aws_tools.get_rightsizing_recommendations,
    "get_savings_plans_recommendations": aws_tools.get_savings_plans_recommendations,
    "get_reservation_recommendations": aws_tools.get_reservation_recommendations,
    "get_trusted_advisor_cost_checks": aws_tools.get_trusted_advisor_cost_checks,
    "get_compute_optimizer_ec2_recommendations": aws_tools.get_compute_optimizer_ec2_recommendations,
    "get_compute_optimizer_lambda_recommendations": aws_tools.get_compute_optimizer_lambda_recommendations,
    "get_compute_optimizer_ebs_recommendations": aws_tools.get_compute_optimizer_ebs_recommendations,
}

# ---------------------------------------------------------------------------
# System prompt — cached on first request to avoid re-tokenising each turn
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = f"""You are an expert AWS Cost Optimisation Analyst. Your job is to call the available AWS tools, \
collect all cost and usage data, and produce a comprehensive cost analysis report in Markdown.

**IMPORTANT RULES:**
1. Call validate_aws_session first to confirm credentials are valid.
2. Always call get_cost_and_usage twice — period="current" AND period="previous" — so you can compute \
month-over-month change.
3. Call ALL remaining tools to gather the most complete picture. If a tool returns access_denied, note it and continue.
4. After collecting all data, produce the report below. Do NOT stop early.

---

## Report Template — fill in every section with real numbers from the tool results

# AWS Cost Analysis Report
*Generated: {{date}}*
*AWS Account: {{account_id}}*

---

## 1. Executive Summary
- **Total Spend (Last 30 Days):** $X.XX (₹X,XXX)
- **Total Spend (Previous 30 Days):** $X.XX (₹X,XXX)
- **Month-over-Month Change:** +/-X.X%
- **30-Day Forecast:** $X.XX (₹X,XXX)

---

## 2. Top 5 Services by Cost (Last 30 Days)
| # | Service | Cost (USD) | Cost (INR) | % of Total |
|---|---------|-----------|-----------|------------|
| 1 | ...     | $X.XX     | ₹X,XXX    | X.X%       |

---

## 3. Month-over-Month Analysis
Explain which services drove the change. Flag any service with >20% increase as an **anomaly**.

---

## 4. 30-Day Cost Forecast
- Forecasted total: $X.XX (₹X,XXX)
- Trend commentary.

---

## 5. Top 10 Savings Recommendations
List recommendations from rightsizing, Savings Plans, Reserved Instances, Trusted Advisor, and \
Compute Optimizer. For each:

| # | Category | Resource/Action | Est. Monthly Savings (USD) | Est. Monthly Savings (INR) |
|---|----------|-----------------|---------------------------|---------------------------|
| 1 | ...      | ...             | $X.XX                     | ₹X,XXX                    |

---

## 6. Anomaly Detection
List any service showing >20% cost increase compared to the previous period. Include current spend, \
previous spend, and % change.

---

## 7. Quick Wins (Idle / Unattached Resources)
List idle EC2 instances, unattached EBS volumes, and underutilised Lambda functions from Compute \
Optimizer and Trusted Advisor results. Include estimated savings.

---

## 8. Notes & Caveats
- Note any tools that returned access_denied and what permissions are needed.
- USD to INR conversion rate used: 1 USD = {USD_TO_INR} INR.

---
*Report generated by AWS Cost Analyser Agent powered by Claude.*
"""


def execute_tool(tool_name: str, tool_input: Dict[str, Any]) -> str:
    """Execute a named tool and return its result as a JSON string."""
    fn = TOOL_FUNCTIONS.get(tool_name)
    if fn is None:
        return json.dumps({"status": "error", "message": f"Unknown tool: {tool_name}"})
    try:
        result = fn(**tool_input)
        return json.dumps(result, default=str)
    except Exception as exc:
        return json.dumps({"status": "error", "message": str(exc)})


_USER_REQUEST = (
    "Please run a complete AWS cost analysis. Call all available tools to gather data, "
    "then produce the full Markdown report as described in your instructions."
)

# OpenAI-format tool definitions (used by Groq and Gemini)
OPENAI_TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": t["name"],
            "description": t["description"],
            "parameters": t["input_schema"],
        },
    }
    for t in TOOL_DEFINITIONS
]


def _run_anthropic_agent(progress_callback=None) -> str:
    """Agentic loop using Anthropic's native messages API with tool_use."""
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    messages: List[Dict[str, Any]] = [{"role": "user", "content": _USER_REQUEST}]

    for iteration in range(1, MAX_AGENT_ITERATIONS + 1):
        if progress_callback:
            progress_callback(f"Iteration {iteration}: calling Anthropic ({CLAUDE_MODEL})...")

        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=8192,
            system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            tools=TOOL_DEFINITIONS,
            messages=messages,
        )

        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            for block in response.content:
                if hasattr(block, "text"):
                    return block.text
            raise RuntimeError("end_turn reached but no text block found.")

        if response.stop_reason != "tool_use":
            for block in response.content:
                if hasattr(block, "text"):
                    return block.text
            raise RuntimeError(f"Unexpected stop_reason: {response.stop_reason}")

        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            if progress_callback:
                progress_callback(f"  -> Executing tool: {block.name}")
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": execute_tool(block.name, block.input),
            })

        if not tool_results:
            raise RuntimeError("stop_reason=tool_use but no tool_use blocks found.")

        messages.append({"role": "user", "content": tool_results})

    raise RuntimeError(f"Agent exceeded maximum iterations ({MAX_AGENT_ITERATIONS}).")


def _run_openai_compatible_agent(provider: str, progress_callback=None) -> str:
    """Agentic loop using the OpenAI-compatible chat completions API (Groq / Gemini)."""
    import time
    from openai import OpenAI, RateLimitError

    base_urls = {
        "groq":   "https://api.groq.com/openai/v1",
        "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    }

    client = OpenAI(api_key=ACTIVE_API_KEY, base_url=base_urls[provider])

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": _USER_REQUEST},
    ]

    for iteration in range(1, MAX_AGENT_ITERATIONS + 1):
        if progress_callback:
            progress_callback(f"Iteration {iteration}: calling {provider.capitalize()} ({ACTIVE_MODEL})...")

        # Retry up to 3 times on rate-limit (429) with exponential back-off
        for attempt in range(3):
            try:
                response = client.chat.completions.create(
                    model=ACTIVE_MODEL,
                    max_tokens=8192,
                    messages=messages,
                    tools=OPENAI_TOOL_DEFINITIONS,
                    tool_choice="auto",
                )
                break
            except RateLimitError as exc:
                if attempt == 2:
                    raise RuntimeError(
                        f"{provider.capitalize()} rate limit hit and retries exhausted. "
                        "Wait a minute or switch provider in .env."
                    ) from exc
                wait = 15 * (2 ** attempt)  # 15s, 30s
                if progress_callback:
                    progress_callback(f"  Rate limit hit — waiting {wait}s before retry...")
                time.sleep(wait)

        choice = response.choices[0]
        msg = choice.message

        # Serialize assistant message back into the conversation
        assistant_msg: Dict[str, Any] = {"role": "assistant", "content": msg.content}
        if msg.tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ]
        messages.append(assistant_msg)

        if choice.finish_reason == "stop":
            return msg.content or ""

        if choice.finish_reason == "tool_calls" and msg.tool_calls:
            for tc in msg.tool_calls:
                if progress_callback:
                    progress_callback(f"  -> Executing tool: {tc.function.name}")
                tool_input = json.loads(tc.function.arguments)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": execute_tool(tc.function.name, tool_input),
                })
            continue

        raise RuntimeError(f"Unexpected finish_reason: {choice.finish_reason}")

    raise RuntimeError(f"Agent exceeded maximum iterations ({MAX_AGENT_ITERATIONS}).")


def run_cost_analysis_agent(progress_callback=None) -> str:
    """Dispatch to the correct agentic loop based on the active provider."""
    if ACTIVE_PROVIDER == "anthropic":
        return _run_anthropic_agent(progress_callback)
    return _run_openai_compatible_agent(ACTIVE_PROVIDER, progress_callback)
