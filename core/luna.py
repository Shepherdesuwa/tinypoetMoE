"""Responses API receipts used by the Luna V1 composition corpus builder."""

import json
import re
import threading
import time
from collections import Counter

import requests

from core.files import write_json
from data.sft import read_json


MODEL = "gpt-6-luna"
URL = "https://api.openai.com/v1/responses"


def object_schema(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


class Luna:
    def __init__(self, key, directory, *, model=MODEL, reasoning_effort="none"):
        self.key = key
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.local = threading.local()

    def responses(self, tag, tasks, output_format, *, prompt):
        path = self.directory / f"{tag}.json"
        if path.is_file():
            return read_json(path)
        if not prompt.strip():
            raise ValueError("An explicit teacher prompt must be nonempty")
        query = json.dumps(tasks, ensure_ascii=False, separators=(",", ":"))
        limit = min(14000, 400 + sum(t.get("budget", 170) for t in tasks))
        payload = {
            "model": self.model, "service_tier": "default", "store": False,
            "reasoning": {"effort": self.reasoning_effort},
            "max_output_tokens": limit,
            "input": prompt + "\n" + query, "text": {"format": output_format},
        }
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
        for attempt in range(6):
            try:
                response = self.local.session.post(URL, json=payload,
                    headers={"Authorization": "Bearer " + self.key}, allow_redirects=False, timeout=(12, 180))
                data = response.json()
            except (requests.RequestException, ValueError):
                if attempt == 5:
                    raise RuntimeError("OpenAI Responses API transport failed after retries") from None
                time.sleep(min(30, 2**attempt))
                continue
            code = (data.get("error") or {}).get("code")
            if not isinstance(code, str) or not re.fullmatch(r"[a-z_]{2,60}", code):
                code = None
            if response.status_code in {408, 429, 500, 502, 503, 504} and code not in {
                "insufficient_quota", "billing_hard_limit_reached", "billing_not_active", "credit_balance_exhausted",
            }:
                if attempt < 5:
                    delay = response.headers.get("Retry-After", "")
                    time.sleep(max(min(30, 2**attempt), min(40, float(delay)) if delay.isdecimal() else 0))
                    continue
            if not response.ok and code != "invalid_prompt":
                raise RuntimeError(f"OpenAI Responses API HTTP {response.status_code} ({code or 'unknown_error'})")
            output = []
            if data.get("status") == "completed":
                message = "".join(part["text"] for item in data.get("output", []) if item["type"] == "message"
                                  for part in item.get("content", []) if part.get("type") == "output_text")
                try:
                    output = json.loads(message)["items"]
                except (ValueError, KeyError, TypeError):
                    pass
            receipt = {
                "model": data.get("model", self.model), "service_tier": data.get("service_tier", "default"),
                "response_id": data.get("id"), "usage": data.get("usage"), "status": data.get("status"),
                "tasks": len(tasks), "items": output,
            }
            write_json(path, receipt)
            return receipt
        raise RuntimeError("OpenAI Responses API was unavailable after retries")


def teacher_metadata(receipt):
    return {k: receipt[k] for k in ("model", "service_tier", "response_id")}


def usage_report(receipts):
    counts = Counter()
    for path in receipts.glob("*.json"):
        entry = read_json(path)
        usage = entry.get("usage") or {}
        counts["requests"] += 1
        counts["attempted_items"] += entry["tasks"]
        counts["input_tokens"] += usage.get("input_tokens", 0)
        counts["output_tokens"] += usage.get("output_tokens", 0)
        details = usage.get("input_tokens_details") or {}
        counts["cached_input_tokens"] += details.get("cached_tokens", 0)
        counts["cache_write_tokens"] += details.get("cache_write_tokens", 0)
        counts["cache_write_12h_tokens"] += (details.get("cache_write_tokens_details") or {}).get("ttl_12h_tokens", 0)
    base = counts["input_tokens"] - counts["cached_input_tokens"] - counts["cache_write_tokens"]
    total = (base * 0.10 + counts["cached_input_tokens"] * 0.01 + counts["output_tokens"] * 0.50
             + (counts["cache_write_tokens"] - counts["cache_write_12h_tokens"]) * 0.125
             + counts["cache_write_12h_tokens"] * 0.25)
    return {**counts, "usd_at_list_price": round(total / 1_000_000, 6), "model": MODEL, "service_tier": "default"}
