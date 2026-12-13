"""Measure the supplied fieldbus MCQ through the standalone ChatUI proxy."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import httpx
from dotenv import dotenv_values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", help="Proxy URL; defaults to /api/chat or /api/vlm with --image")
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image", type=Path, help="Optional original question image")
    args = parser.parse_args()
    args.url = args.url or ("http://127.0.0.1:9012/api/vlm" if args.image else "http://127.0.0.1:9012/api/chat")
    root = Path(__file__).resolve().parent.parent
    environment = dotenv_values(root / ".env")
    payload = {
        "message": "Câu 2. (Chọn nhiều đáp án) Những hệ thống nào sau đây thuộc nhóm bus trường hoặc bus cảm biến/chấp hành được sử dụng rộng rãi?",
        "options": {
            "A": "PROFIBUS, INTERBUS, CAN",
            "B": "Foundation Fieldbus, DeviceNet, AS-i",
            "C": "Modbus, ControlNet, WorldFIP",
            "D": "ATM, FDDI, IPX/SPX",
        },
        "answer_mode": "multiple",
        "top_k": 7,
        "thinking": False,
    }
    if args.image:
        import base64
        import mimetypes

        mime = mimetypes.guess_type(args.image.name)[0]
        if mime not in {"image/png", "image/jpeg", "image/webp"}:
            parser.error("--image must be PNG, JPEG or WebP")
        payload = {**payload, "message": "", "options": None,
                   "image": f"data:{mime};base64,{base64.b64encode(args.image.read_bytes()).decode()}"}
    record = {
        "label": args.label,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "url": args.url,
        "input_mode": "image" if args.image else "transcribed_text",
        "model": environment.get("LLM_MODEL"),
        "source_prompt_sha256": hashlib.sha256(
            (root / "packages/modules/agentic_rag/prompts.py").read_bytes()
        ).hexdigest(),
        "request": {k: v for k, v in payload.items() if k != "image"},
        "expected_selected_options": ["A", "B", "C"],
    }
    started = perf_counter()
    try:
        response = httpx.post(args.url, json=payload, timeout=180, trust_env=False)
        record["client_ms"] = round((perf_counter() - started) * 1000, 3)
        record["http_status"] = response.status_code
        record["response"] = response.json()
        record["correct"] = response.is_success and record["response"].get("selected_options") == record["expected_selected_options"]
    except (httpx.HTTPError, ValueError) as exc:
        record["client_ms"] = round((perf_counter() - started) * 1000, 3)
        record["error"] = f"{type(exc).__name__}: {exc}"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = record.get("response", {})
    print(json.dumps({"output": str(args.output), "client_ms": record["client_ms"],
                      "answer": result.get("answer"), "performance": result.get("performance"),
                      "error": record.get("error")}, ensure_ascii=True))
    if record.get("http_status") != 200 or not record.get("correct"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
