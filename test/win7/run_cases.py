#!/usr/bin/env python3
"""Runs the Windows 7 behavioral suite against a pig binary.

The cases come from the upstream pi parity scenarios. They cover the faux
provider stream, the JSON event trajectory, tools, sessions, RPC input,
clipboard images and CLI behavior.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Case:
    name: str
    args: list
    cwd: Path
    agent: Path
    home: Path
    exit: int | None = 0
    contains: list = field(default_factory=list)
    forbidden: list = field(default_factory=list)
    stderr_contains: list = field(default_factory=list)
    stdin: bytes | None = b""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", default=os.environ.get("PIG_BIN", str(ROOT / "pig-win7-test.exe")))
    parser.add_argument("--out", default="")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args()

    pig = Path(args.binary).resolve()
    if not pig.exists():
        print(f"binary not found: {pig}")
        return 2

    if args.out:
        run = Path(args.out).resolve()
    else:
        run = ROOT / "test" / "win7" / "runs" / time.strftime("%Y%m%d-%H%M%S")
    run.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="pigwin7-"))

    tools = work / "tools"
    shutil.copytree(ROOT / "test/win7/testdata/tools", tools)
    tools_space = work / "tools with space"
    shutil.copytree(ROOT / "test/win7/testdata/tools", tools_space)
    cli = work / "cli"
    shutil.copytree(ROOT / "test/win7/testdata/cli", cli / "testdata")
    clipboard = work / "clipboard"
    shutil.copytree(ROOT / "test/win7/testdata/clipboard", clipboard / "testdata")
    slash = work / "slash"
    shutil.copytree(ROOT / "test/win7/testdata/yaml-prompts", slash / "testdata/yaml-prompts")
    retry_agent = work / "retry" / "retry-pig-agent"
    shutil.copytree(ROOT / "test/win7/testdata/retry-pig-agent", retry_agent)

    def fallback_fixture(name):
        dest = work / name / "model-fallback"
        shutil.copytree(ROOT / "test/win7/testdata/model-fallback", dest)
        cwd = (dest / "cwd").resolve()
        for session in (cwd / "sessions").glob("*.jsonl"):
            lines = session.read_text(encoding="utf-8").split("\n")
            header = json.loads(lines[0])
            header["cwd"] = str(cwd)
            lines[0] = json.dumps(header, separators=(",", ":"))
            session.write_text("\n".join(lines), encoding="utf-8")
        return dest

    fallback_print = fallback_fixture("fallback-print")
    fallback_json = fallback_fixture("fallback-json")

    cases = []

    def add(name, argv, cwd, agent, home, **kw):
        cases.append(Case(name, argv, cwd, agent, home, **kw))

    def faux_print(prompt, extra=()):
        return ["--no-stdin", "--no-extensions", "--model", "test-faux/faux-1", "--print", prompt, *extra]

    def faux_json(name, prompt, extra=()):
        return [
            "--mode", "json", "--no-stdin", "--model", "test-faux/faux-1",
            "--system-prompt", "JSON event probe.", "--no-context-files", "--no-skills",
            "--session-dir", str(work / f"sessions-{name}"), prompt, *extra,
        ]

    add("faux01", faux_print("What is 20+22?"), ROOT, work / "agent-faux01", work / "home-faux01", contains=[b"42"])
    add("faux02", faux_print("Run: expr 20 + 22"), ROOT, work / "agent-faux02", work / "home-faux02", contains=[b"42"])
    add("faux03", faux_print("this is unrecognized by faux"), ROOT, work / "agent-faux03", work / "home-faux03",
        exit=1, contains=[b"test-faux: unhandled request"])
    add("faux05", faux_print("Run: bash with invalid args"), ROOT, work / "agent-faux05", work / "home-faux05",
        contains=[b'Validation failed for tool "bash":', b"  - command: expected string, got array", b'"command": []'])
    add("faux06", faux_print("Run: bash control-chars"), ROOT, work / "agent-faux06", work / "home-faux06", contains=[b"sanitized"])
    add("faux07", faux_print("Run: parallel reads"), ROOT, work / "agent-faux07", work / "home-faux07", contains=[b"parallel-done"])
    add("faux08", faux_print("Trigger: retryable provider error"), ROOT, retry_agent, work / "home-faux08",
        contains=[b"retry-ok"], forbidden=[b"please retry your request", b"test-faux: unhandled request", b"panic:"])

    add("tools01", faux_print("Run: expr 20 + 22"), tools, work / "agent-tools01", work / "home-tools01", contains=[b"42"])
    add("tools02", faux_print("Run: read parity-read-target.txt"), tools, work / "agent-tools02", work / "home-tools02", contains=[b"done"])
    add("tools03", faux_print("Run: write parity-write-output.txt"), tools, work / "agent-tools03", work / "home-tools03", contains=[b"wrote"])
    add("tools04", faux_print("Run: grep hello"), tools, work / "agent-tools04", work / "home-tools04", contains=[b"found"])
    add("tools05", faux_print("Run: find path glob", ["--tools", "find"]), tools / "find-regressions", work / "agent-tools05", work / "home-tools05",
        contains=[b"src/foo/bar/example.spec.ts"])
    add("tools06", faux_print("Run: ls here"), tools, work / "agent-tools06", work / "home-tools06", contains=[b"listed-ls"])
    add("tools07", faux_print("Run: edit parity-edit-target.txt"), tools, work / "agent-tools07", work / "home-tools07", contains=[b"edited"])
    add("tools08", faux_print("Run: expr 20 + 22"), ROOT, work / "agent-tools08", work / "home-tools08", contains=[b"42"])
    add("tools09", faux_print("Run: read parity-read-target.txt"), tools, work / "agent-tools09", work / "home-tools09", contains=[b"done"])
    add("tools10", faux_print("Run: write then edit parity-batched-target.txt"), tools, work / "agent-tools10", work / "home-tools10", contains=[b"batched-done"])
    add("tools13", faux_print("Run: noncanonical read"), tools, work / "agent-tools13", work / "home-tools13",
        contains=[b"line two\nline three"], forbidden=[b"Validation failed", b"hello from parity"])
    add("tools15", faux_print("Run: find scoped ignores", ["--tools", "find"]), tools / "find-regressions", work / "agent-tools15", work / "home-tools15",
        contains=[b"a/deep/kept.txt\na/kept.txt\nb/ignored.txt\nb/kept.txt\nroot.txt"],
        forbidden=[b"a/ignored.txt", b"a/deep/ignored.txt", b"secret.txt"])
    add("tools29", faux_print("Run: find dot slash glob", ["--tools", "find"]), tools / "find-regressions", work / "agent-tools29", work / "home-tools29",
        contains=[b"src/foo/bar/example.spec.ts"])
    add("tools30", faux_print("Run: find anchored glob", ["--tools", "find"]), tools / "find-regressions", work / "agent-tools30", work / "home-tools30",
        contains=[b"src/foo/bar/example.spec.ts"], forbidden=[b"some/parent/child/test.spec.ts"])
    add("tools31", faux_print("Run: bash long last line", ["--tools", "bash"]), ROOT, work / "agent-tools31", work / "home-tools31",
        contains=[b"xxxxEND\n\n[Showing last 50.0KB of line 2 (line is "], forbidden=[b"Showing lines 3-2", b"(no output)", b"short"])
    add("tools36", faux_print("Run: bash long line blank line", ["--tools", "bash"]), ROOT, work / "agent-tools36", work / "home-tools36",
        contains=[b"yyyyEND\n\n\n[Showing last 50.0KB of line 2 (line is 0B). Full output: "], forbidden=[b"(no output)", b"short"])
    add("tools03-space-cwd", faux_print("Run: write parity-write-output.txt"), tools_space,
        work / "agent with space", work / "home with space", contains=[b"wrote"])

    add("print02", ["--no-stdin", "--model", "test-faux/faux-1", "--no-session", "--no-context-files", "--no-skills",
                    "--system-prompt", "Print admission probe.", "--print", "What is 20+22?"],
        ROOT, work / "agent-print02", work / "home-print02", contains=[b"42"])
    add("json01", faux_json("json01", "What is 20+22?"), ROOT, work / "agent-json01", work / "home-json01",
        contains=[b'"type":"session"', b'"type":"agent_start"', b'"type":"turn_start"', b'"role":"user"', b'"role":"assistant"',
                  b'"type":"text_start"', b'"type":"text_delta"', b'"delta":"42"', b'"type":"text_end"', b'"content":"42"',
                  b'"type":"message_end"', b'"type":"turn_end"', b'"type":"agent_end"', b'"type":"agent_settled"'],
        forbidden=[b'"partial":', b'"mode":"json"'])
    add("json05", faux_json("json05", "Run: bash failing exit"), ROOT, work / "agent-json05", work / "home-json05",
        contains=[b'"type":"tool_execution_end"', b'"text":"failed-bash-done"', b'"isError":true'], forbidden=[b'"partial":'])
    add("json08", faux_json("json08", "Run: expr 20 + 22", ["--no-extensions"]), ROOT, work / "agent-json08", work / "home-json08",
        contains=[b'"partialResult":{"content":[]}', b'"partialResult":{"content":[{"type":"text","text":"42\\n"}],"details":{}}'],
        forbidden=[b'"partialResult":{"content":"'])
    add("json-bash-success", faux_json("jsonbash", "Run: expr 20 + 22"), ROOT, work / "agent-jsonbash", work / "home-jsonbash",
        contains=[b'"type":"tool_execution_end"', b'"toolName":"bash"', b'"text":"42\\n"', b'"isError":false'],
        forbidden=[b'"isError":true'])
    add("json34", faux_json("json34", "Trigger: connection closed provider error"), ROOT, retry_agent, work / "home-json34",
        contains=[b'"type":"auto_retry_start","attempt":1,"maxAttempts":1,"delayMs":1,"errorMessage":"Connection closed."',
                  b'"delta":"retry-ok"', b'"type":"auto_retry_end","success":true,"attempt":1', b'"type":"agent_settled","aborted":false'],
        forbidden=[b'"test-faux: unhandled request"'])

    add("cliutils01", ["--mode", "json", "--no-stdin", "--model", "test-faux/faux-1", "--system-prompt", "File bytes probe.",
                       "--no-context-files", "--no-skills", "--session-dir", str(work / "sessions-cli01"),
                       "@testdata/cli-file.txt", "prompt-after-file"],
        cli, work / "agent-cli01", work / "home-cli01", contains=[b"\\n\\n</file>\\nprompt-after-file", b'"text":"cli-file-ok"'])
    add("cliutils08", ["--no-stdin", "--model", "test-faux/faux-1", "--print", "describe sample image", "@testdata/sample.png"],
        cli, work / "agent-cli08", work / "home-cli08", contains=[b"cli-image-mime-ok"])
    add("clipboard04", ["--no-stdin", "--model", "test-faux/faux-1", "--print", "describe resized image", "@large.png"],
        clipboard / "testdata", work / "agent-clip04", work / "home-clip04", contains=[b"cli-image-resize-ok"])
    add("clipboard06", ["--no-stdin", "--model", "test-faux/faux-1", "--print", "describe sample image", "@sample.bmp"],
        clipboard / "testdata", work / "agent-clip06", work / "home-clip06", contains=[b"cli-image-mime-ok"])
    add("slash10", ["--no-stdin", "--no-session", "--model", "test-faux/faux-1", "--prompt-template", "testdata/yaml-prompts", "-p", "/valid"],
        slash, work / "agent-slash10", work / "home-slash10", contains=[b"prompt-template-ok"],
        forbidden=[b"Warning:", b"invalid.md", b"Nested mappings"])

    add("print13", ["--no-stdin", "-p", "reply with exactly: fallback-ok",
                    "--session", str(fallback_print / "cwd" / "sessions" / "a.jsonl"),
                    "--system-prompt", "Print probe.", "--no-context-files", "--no-skills", "--no-tools", "--no-extensions", "--offline"],
        fallback_print / "cwd", fallback_print / "pig-agent", work / "home-print13",
        contains=[b"fallback-ok"], forbidden=[b"panic:", b"goroutine "], stderr_contains=[b"Could not restore model"])
    add("json17", ["--mode", "json", "--no-stdin", "-p", "reply with exactly: fallback-ok",
                   "--session", str(fallback_json / "cwd" / "sessions" / "a.jsonl"),
                   "--system-prompt", "Print probe.", "--no-context-files", "--no-skills", "--no-tools", "--no-extensions", "--offline"],
        fallback_json / "cwd", fallback_json / "pig-agent", work / "home-json17",
        contains=[b"fallback-ok"], forbidden=[b"panic:", b"goroutine "], stderr_contains=[b"Could not restore model"])

    add("session-first", ["--session-id", "s1", "--session-dir", str(work / "sessions"), "--no-stdin", "--model", "test-faux/faux-1", "-p", "What is 20+22?"],
        ROOT, work / "agent-session", work / "home-session", contains=[b"42"])

    add("cli-list-models", ["--list-models"], ROOT, work / "agent-cli", work / "home-cli", contains=[b"test-faux", b"faux-1"])
    add("cli-status", ["status", "--json"], ROOT, work / "agent-cli", work / "home-cli", contains=[b'"healthy":true'])
    add("cli-version", ["version"], ROOT, work / "agent-cli", work / "home-cli", contains=[b"go1.20.14", b"windows/amd64"])
    add("cli-diagnose", ["diagnose"], ROOT, work / "agent-cli", work / "home-cli", contains=[b"pig diagnostics"])
    add("cli-mcp-list", ["mcp", "list"], ROOT, work / "agent-cli", work / "home-cli", contains=[b"No MCP servers"])
    add("cli-piglet-list", ["piglet", "list"], ROOT, work / "agent-cli", work / "home-cli", contains=[b"No piglets"])
    add("cli-package-list", ["package", "list"], ROOT, work / "agent-cli", work / "home-cli", contains=[b"No packages"])
    add("cli-help", ["--help"], ROOT, work / "agent-cli", work / "home-cli", contains=[b"--print"])
    add("cli-version-flag", ["--version"], ROOT, work / "agent-cli", work / "home-cli", contains=[b"1.7.0"])
    add("cli-bad-flag", ["--definitely-not-a-flag", "-p", "--no-stdin", "hi"], ROOT, work / "agent-cli", work / "home-cli",
        exit=1, contains=[b"Unknown option"])
    add("cli-missing-model", ["--model", "no-such-provider/no-such-model", "-p", "--no-stdin", "hi"], ROOT, work / "agent-cli", work / "home-cli",
        exit=1, contains=[b"not found"])
    add("cli-no-auth", ["--model", "openai/gpt-4o", "-p", "--no-stdin", "--offline", "hi"], ROOT, work / "agent-cli", work / "home-cli",
        exit=None, forbidden=[b"panic:"])

    rpc01 = (ROOT / "test/win7/testdata/rpc/rpc01.jsonl").read_bytes()
    rpc03 = (ROOT / "test/win7/testdata/rpc/rpc03.jsonl").read_bytes()
    add("rpc01", ["--mode", "rpc", "--offline", "--no-extensions", "--session-dir", str(work / "sessions-rpc01")],
        ROOT, work / "agent-rpc01", work / "home-rpc01", contains=[b'"command":"parse"', b'"command":"hello"'], stdin=rpc01)
    add("rpc03", ["--mode", "rpc", "--offline", "--no-extensions", "--model", "test-faux/faux-1", "--session-dir", str(work / "sessions-rpc03")],
        ROOT, work / "agent-rpc03", work / "home-rpc03",
        contains=[b'"command":"set_session_name"', b'"command":"set_auto_retry"', b'"success":true'], stdin=rpc03)

    failures = 0
    base_env = os.environ.copy()
    for key in list(base_env):
        if key.startswith("PIG_") or key.startswith("PI_"):
            base_env.pop(key, None)
    for case in cases:
        case.agent.mkdir(parents=True, exist_ok=True)
        case.home.mkdir(parents=True, exist_ok=True)
        env = base_env.copy()
        env.update({
            "PIG_TEST_FAUX": "1",
            "PIG_QUIET_STARTUP": "1",
            "PIG_OFFLINE": "1",
            "PIG_CODING_AGENT_DIR": str(case.agent),
            "PI_CODING_AGENT_DIR": str(case.agent),
            "PIG_HOME": str(case.home),
            "PI_HOME": str(case.home),
            "HOME": str(case.home),
        })
        try:
            result = subprocess.run([str(pig), *case.args], cwd=case.cwd, env=env, input=case.stdin,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=args.timeout)
        except subprocess.TimeoutExpired:
            failures += 1
            print(f"FAIL {case.name}: timeout")
            continue
        (run / f"{case.name}.log").write_bytes(result.stdout + result.stderr)
        combined = result.stdout + result.stderr
        problems = []
        if case.exit is not None and result.returncode != case.exit:
            problems.append(f"exit {result.returncode} != {case.exit}")
        for needle in case.contains:
            if needle not in combined:
                problems.append(f"missing {needle!r}")
        for needle in case.forbidden:
            if needle in combined:
                problems.append(f"forbidden {needle!r}")
        for needle in case.stderr_contains:
            if needle not in result.stderr:
                problems.append(f"stderr missing {needle!r}")
        if problems:
            failures += 1
            print(f"FAIL {case.name}: " + "; ".join(problems))
            print("  stdout:", result.stdout[:400])
            print("  stderr:", result.stderr[:400])
        else:
            print(f"PASS {case.name} exit={result.returncode} stdout={len(result.stdout)} stderr={len(result.stderr)}")

    for path, needles in [
        (tools / "parity-write-output.txt", [b"hello from faux", b"line two"]),
        (tools / "parity-edit-target.txt", [b"REPLACED"]),
        (tools / "parity-batched-target.txt", [b"DONE"]),
    ]:
        data = path.read_bytes() if path.exists() else b""
        missing = [needle for needle in needles if needle not in data]
        if missing:
            failures += 1
            print(f"FAIL file {path.name}: missing {missing!r}")
        else:
            print(f"PASS file {path.name}")

    session_files = list((work / "sessions").glob("*_s1.jsonl"))
    if not session_files:
        failures += 1
        print("FAIL session-file: no *_s1.jsonl in sessions")
    else:
        print("PASS session-file")
        export_path = work / "export.html"
        export_env = base_env.copy()
        export_env.update({
            "PIG_TEST_FAUX": "1", "PIG_QUIET_STARTUP": "1", "PIG_OFFLINE": "1",
            "PIG_CODING_AGENT_DIR": str(work / "agent-session"),
            "PI_CODING_AGENT_DIR": str(work / "agent-session"),
            "PIG_HOME": str(work / "home-session"), "PI_HOME": str(work / "home-session"),
            "HOME": str(work / "home-session"),
        })
        exported = subprocess.run([str(pig), "--export", str(session_files[0]), str(export_path)],
                                  cwd=ROOT, env=export_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        html = export_path.read_bytes() if export_path.exists() else b""
        if exported.returncode != 0 or b"<!DOCTYPE html" not in html:
            failures += 1
            print(f"FAIL session-export: exit={exported.returncode} bytes={len(html)}")
        else:
            print("PASS session-export")

    print(f"run dir: {run}")
    print("failures", failures)
    if not args.keep:
        shutil.rmtree(work, ignore_errors=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
