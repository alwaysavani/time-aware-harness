import re
import os
import json
import datetime
from typing import Optional
import anthropic

def _to_seconds(val: float, unit: str) -> float:
    """Helper to convert values and units to seconds."""
    unit = unit.lower()
    if "hour" in unit or "hr" in unit:
        return val * 3600.0
    elif "minute" in unit or "min" in unit or unit == "m":
        return val * 60.0
    elif "second" in unit or "sec" in unit or unit == "s":
        return val
    return val

def _parse_regex(prompt: str) -> Optional[float]:
    """Stage 1: Regex fast path parser."""
    prompt_lower = prompt.lower()

    # 1. Range Check (e.g., "5 to 10 minutes", "between 1.5 and 2 hours")
    # Rule: take the upper bound (second value)
    range_pattern = r'\b(\d+(?:\.\d+)?)\s*(?:to|-|and)\s*(\d+(?:\.\d+)?)\s*(minutes?|mins?|hours?|hrs?|seconds?|secs?)\b'
    match = re.search(range_pattern, prompt_lower)
    if match:
        val = float(match.group(2))
        unit = match.group(3)
        return _to_seconds(val, unit)

    # 2. Special phrase: "half an hour" or "half hour"
    if "half an hour" in prompt_lower or "half hour" in prompt_lower:
        # Check if preceded by a range, e.g. "15 mins to half an hour"
        range_half_pattern = r'\b(\d+(?:\.\d+)?)\s*(?:minutes?|mins?)\s*(?:to|-|and)\s*(?:half\s+an?\s+hour)\b'
        if re.search(range_half_pattern, prompt_lower):
            return 1800.0
        return 1800.0

    # 3. Direct duration with prefixes (e.g., "stop after 10 minutes", "budget of 5 mins")
    duration_prefix_pattern = r'\b(?:stop after|max(?:imum)?|within|limit(?: of)?|budget of|you have)\s+(?:a\s+)?(\d+(?:\.\d+)?)\s*(minutes?|mins?|hours?|hrs?|seconds?|secs?)\b'
    match = re.search(duration_prefix_pattern, prompt_lower)
    if match:
        val = float(match.group(1))
        unit = match.group(2)
        return _to_seconds(val, unit)

    # 4. Inline duration modifier (e.g., "5-minute search")
    inline_pattern = r'\b(\d+(?:\.\d+)?)-(minute|min|hour|hr|second|sec)s?\b'
    match = re.search(inline_pattern, prompt_lower)
    if match:
        val = float(match.group(1))
        unit = match.group(2)
        return _to_seconds(val, unit)

    # 5. Wall clock target (e.g., "by 3:30 pm", "before 15:00")
    clock_pattern = r'\b(?:before|by|until)\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b'
    match = re.search(clock_pattern, prompt_lower)
    if match:
        target_hour = int(match.group(1))
        target_minute = int(match.group(2)) if match.group(2) else 0
        am_pm = match.group(3)

        # Convert PM hours
        if am_pm == "pm" and target_hour < 12:
            target_hour += 12
        elif am_pm == "am" and target_hour == 12:
            target_hour = 0

        now = datetime.datetime.now()
        target_dt = now.replace(hour=target_hour, minute=target_minute, second=0, microsecond=0)

        # If target is in the past and no AM/PM specified, guess PM (e.g. it is 10am and target is 3 -> 3pm)
        if target_dt <= now and am_pm is None and target_hour < 12:
            pm_hour = target_hour + 12
            if pm_hour < 24:
                target_dt = target_dt.replace(hour=pm_hour)

        # Still in the past? Target must be for tomorrow
        if target_dt <= now:
            target_dt += datetime.timedelta(days=1)

        return (target_dt - now).total_seconds()

    # 6. Fallback general duration pattern (e.g., "1.5 hours", "10 mins")
    general_pattern = r'\b(\d+(?:\.\d+)?)\s*(hours?|hrs?|minutes?|mins?|seconds?|secs?)\b'
    match = re.search(general_pattern, prompt_lower)
    if match:
        val = float(match.group(1))
        unit = match.group(2)
        return _to_seconds(val, unit)

    return None

def _parse_model(prompt: str) -> Optional[float]:
    """Stage 2: Model fallback parser using Claude Haiku."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None

    try:
        client = anthropic.Anthropic()
        system_prompt = (
            "You are a precise JSON parser. Your task is to extract a time constraint/timeout in seconds "
            "from the user's natural language prompt. Output ONLY valid JSON in the format:\n"
            '{"seconds": <integer_or_float_or_null>}\n'
            "Do not include any explanation or markdown formatting. Only output the JSON object.\n"
            "If a range is given (e.g. 5 to 10 minutes), extract the upper bound in seconds. "
            "If no time constraint is found, set the value to null."
        )

        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=100,
            system=system_prompt,
            messages=[{"role": "user", "content": prompt}],
            timeout=10.0
        )

        text = "".join([b.text for b in response.content if b.type == "text"]).strip()
        
        # Clean markdown wrappers if any
        if text.startswith("```json"):
            text = text[7:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

        data = json.loads(text)
        seconds = data.get("seconds")
        if seconds is not None:
            return float(seconds)
    except Exception:
        # Never raise, return None on failure
        pass
    return None

def parse_timeout(prompt: str) -> Optional[float]:
    """
    Extracts a time constraint in seconds from a natural language prompt.
    Tries regex parsing first (Stage 1), then falls back to Haiku model parsing (Stage 2).
    Returns seconds (float), or None if no time constraint is found.
    Idempotent and side-effect free. Never raises.
    """
    try:
        # Stage 1: Regex
        regex_result = _parse_regex(prompt)
        if regex_result is not None:
            return regex_result

        # Stage 2: Model Fallback
        return _parse_model(prompt)
    except Exception:
        return None
