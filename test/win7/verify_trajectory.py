#!/usr/bin/env python3
"""Checks the JSON event trajectories written by run_cases.py.

The expected sequences are the ones the upstream pi parity scenarios record.
"""

import json
import sys
from pathlib import Path

RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "runs" / "latest"
failures = 0


def load(name):
    path = RUN / f"{name}.log"
    text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
    events = []
    for line in text.splitlines():
        if not line.startswith("{"):
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return text, events


def signature(events):
    result = []
    for event in events:
        kind = event.get("type")
        message = event.get("message")
        role = message.get("role") if isinstance(message, dict) else None
        subtype = None
        if kind == "message_update":
            update = event.get("assistantMessageEvent") or {}
            subtype = update.get("type")
        result.append((kind, role, subtype))
    return result


def check_sequence(name, expected):
    global failures
    _, events = load(name)
    actual = signature(events)
    if actual != expected:
        failures += 1
        print(f"FAIL trajectory {name}")
        for index in range(max(len(actual), len(expected))):
            a = actual[index] if index < len(actual) else None
            e = expected[index] if index < len(expected) else None
            if a != e:
                print(f"  {index}: actual={a} expected={e}")
    else:
        print(f"PASS trajectory {name} ({len(actual)} events)")


def check_text(name, needles):
    global failures
    text, _ = load(name)
    missing = [needle for needle in needles if needle not in text]
    if missing:
        failures += 1
        print(f"FAIL text {name}: missing {missing!r}")
    else:
        print(f"PASS text {name}")


def check_tool(name, exit_code, is_error):
    global failures
    _, events = load(name)
    ends = [event for event in events if event.get("type") == "tool_execution_end"]
    if not ends:
        failures += 1
        print(f"FAIL tool {name}: no tool_execution_end")
        return
    end = ends[0]
    structured = ((end.get("result") or {}).get("structuredContent") or {})
    if structured.get("exit_code") != exit_code or end.get("isError") is not is_error:
        failures += 1
        print(f"FAIL tool {name}: exit={structured.get('exit_code')} isError={end.get('isError')}")
    else:
        print(f"PASS tool {name} exit_code={exit_code} isError={is_error}")


text_cycle = [
    ("session", None, None),
    ("agent_start", None, None),
    ("turn_start", None, None),
    ("message_start", "system", None),
    ("message_end", "system", None),
    ("message_start", "user", None),
    ("message_end", "user", None),
    ("message_start", "assistant", None),
    ("message_update", None, "text_start"),
    ("message_update", None, "text_delta"),
    ("message_update", None, "text_end"),
    ("message_end", "assistant", None),
    ("turn_end", "assistant", None),
    ("agent_end", None, None),
    ("agent_settled", None, None),
]

tool_cycle = [
    ("session", None, None),
    ("agent_start", None, None),
    ("turn_start", None, None),
    ("message_start", "system", None),
    ("message_end", "system", None),
    ("message_start", "user", None),
    ("message_end", "user", None),
    ("message_start", "assistant", None),
    ("message_update", None, "toolcall_start"),
    ("message_update", None, "toolcall_delta"),
    ("message_update", None, "toolcall_end"),
    ("message_end", "assistant", None),
    ("tool_execution_start", None, None),
    ("tool_execution_update", None, None),
    ("tool_execution_update", None, None),
    ("tool_execution_end", None, None),
    ("message_start", "toolResult", None),
    ("message_end", "toolResult", None),
    ("turn_end", "assistant", None),
    ("turn_start", None, None),
    ("message_start", "assistant", None),
    ("message_update", None, "text_start"),
    ("message_update", None, "text_delta"),
    ("message_update", None, "text_end"),
    ("message_end", "assistant", None),
    ("turn_end", "assistant", None),
    ("agent_end", None, None),
    ("agent_settled", None, None),
]

retry_cycle = [
    ("session", None, None),
    ("agent_start", None, None),
    ("turn_start", None, None),
    ("message_start", "system", None),
    ("message_end", "system", None),
    ("message_start", "user", None),
    ("message_end", "user", None),
    ("message_start", "assistant", None),
    ("message_end", "assistant", None),
    ("turn_end", "assistant", None),
    ("agent_end", None, None),
    ("auto_retry_start", None, None),
    ("entry_appended", None, None),
    ("agent_start", None, None),
    ("turn_start", None, None),
    ("message_start", "assistant", None),
    ("message_update", None, "text_start"),
    ("message_update", None, "text_delta"),
    ("message_update", None, "text_end"),
    ("message_end", "assistant", None),
    ("auto_retry_end", None, None),
    ("turn_end", "assistant", None),
    ("agent_end", None, None),
    ("agent_settled", None, None),
]

check_sequence("json01", text_cycle)
check_sequence("json05", tool_cycle)
check_sequence("json08", tool_cycle)
check_sequence("json-bash-success", tool_cycle)
check_sequence("json34", retry_cycle)
check_tool("json05", 3, True)
check_tool("json-bash-success", 0, False)
check_text("json08", [
    '"partialResult":{"content":[]}',
    '"partialResult":{"content":[{"type":"text","text":"42\\n"}],"details":{}}',
])
check_text("print13", ["Warning: Could not restore model", "fallback-ok"])
check_text("json17", ["Warning: Could not restore model", "fallback-ok"])
check_text("rpc01", ['"command":"parse"', '"command":"hello"'])
check_text("rpc03", ['"command":"set_session_name"', '"command":"set_auto_retry"'])

print("trajectory failures", failures)
sys.exit(1 if failures else 0)
