from __future__ import annotations

import json


def extract_json_object(text: str) -> dict:
    s = (text or "").strip()
    if not s:
        raise ValueError("Empty LLM text.")

    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    start = s.find("{")
    end = s.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("No JSON object found in LLM output.")

    obj = json.loads(s[start : end + 1])
    if not isinstance(obj, dict):
        raise ValueError("JSON root is not object.")
    return obj


def extract_text_from_responses_payload(payload: dict) -> str:
    if not isinstance(payload, dict):
        raise ValueError("Invalid response payload.")

    if isinstance(payload.get("output_text"), str):
        return payload["output_text"]

    output = payload.get("output")
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, dict):
                    continue
                text = block.get("text")
                if isinstance(text, str) and text.strip():
                    return text

    if isinstance(payload.get("text"), str):
        return payload["text"]

    raise ValueError("No text content found in responses payload.")

