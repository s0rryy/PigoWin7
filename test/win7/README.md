# Windows 7 测试

这些脚本在主机上运行构建好的 `pig`，或在 Windows 7 虚拟机中运行发布二进制。测试用例来自 PiGo 的一致性场景，这些场景由上游 Pi 的行为观察得到。

## 前置条件

- Go 1.20.14，用于构建与 `go test`。
- Python 3.12，用于运行脚本。
- `bash.exe` 在 `PATH` 中，供 bash 工具使用。
- `fd.exe` 在 `PATH` 中，供 find 工具使用。fd 10.5 无法在 Windows 7 启动，fd 8.7 可以。
- 测试二进制 `pig-win7-test.exe`，或通过 `PIG_BIN` 指定路径。

## 脚本

- `run_cases.py`：52 个行为用例，覆盖 faux 流式文本、工具循环、全部内置工具、JSON 事件、自动重试、会话与导出、RPC、图片、提示模板、模型回退与 CLI 错误。另做三个工具文件断言和会话文件/导出检查。
- `verify_trajectory.py`：读取 `run_cases.py` 的日志，核对 JSON 事件序列、工具 `exit_code`/`isError` 与 partialResult 内容。文本轨迹 15 个事件，工具循环 28 个事件，连接关闭重试 24 个事件。
- `run_provider_config.py`：在本地启动 SSE 服务，只给 `models.json` 写 OpenAI/Anthropic 的 provider 连接信息，不列模型；分别验证 `openai-completions`、`openai-responses`、`anthropic-messages` 与两个 provider 的默认 API。

## 运行

```powershell
$env:PIG_BIN = ".\pig-win7-test.exe"
python -I test\win7\run_cases.py --out test\win7\runs\<时间戳>
python -I test\win7\verify_trajectory.py test\win7\runs\<时间戳>
python -I test\win7\run_provider_config.py
```

`run_cases.py` 需要真实的 `bash`/`fd`，会创建临时 agent、home 与工作目录，不会写入真实用户配置。`--out` 指定日志目录；不指定时写到 `test/win7/runs/<时间戳>`。

## Windows 7 虚拟机

PiGo 仓库中的 `.vm-win7/win7-vmtest.ps1` 与 `win7-detailed-tests.json` 用于 VMware Windows 7 x64 guest；`win7-tui-test.ps1` 用 ConEmu 验证交互式 TUI。最终验证报告保存在 `docs/evidence/`。
