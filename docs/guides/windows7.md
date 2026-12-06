# Windows 7

## 终端

Windows 7 自带 conhost 不解析 ANSI/VT 序列。交互式 TUI 请在 ConEmu 或 ANSICON 中运行，或使用打印模式：

```powershell
.\pig-win7-amd64.exe -p --model gpt-4o "..."
```

## bash 与 fd

- bash 工具需要 `PATH` 中有 `bash.exe`（Git Bash 或 BusyBox-w32）。
- find 工具会从 `--version` 输出确认 `fd` 的身份。fd 10.5 无法在 Windows 7 启动，fd 8.7 可以。
- 测试夹具 `test/win7/vm/fixtures/bin/` 提供这两个工具；产品运行不依赖该目录。

## RPC

- `pig --mode rpc --listen` 使用 AF_UNIX，Windows 只从 Windows 10 1803 起提供。
- 标准输入输出的 RPC 可用。

## 运行时兼容

- `internal/wintoken` 在伪句柄失败时改用 `OpenProcessToken`，这是 Windows 7 的必需路径。
- `internal/gcpolicy` 只读取 Go 1.20 实际发布的运行时指标。
- 路径可能包含空格；测试覆盖了 `PIG_HOME`、`PIG_CODING_AGENT_DIR` 与工作目录含空格的情况。
