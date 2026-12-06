# 验证记录

验证日期：2026-12-06。工具链：Go 1.20.14 `windows/amd64`。

## 构建

```powershell
$env:GOTOOLCHAIN = "local"
go build -mod=readonly -buildvcs=false -trimpath -ldflags "-s -w" -o pig-win7-amd64.exe ./cmd/pig
```

- 退出码 0。`go version -m pig-win7-amd64.exe` 报告 `go1.20.14`。
- 二进制大小：56 MB。
- SHA-256：`355f6a2a0c4b3a7cfe64b493232a9c5d3bc67cf379ddf4e5044239f3d32d0a62`。
- `go build -mod=readonly ./...` 编译本树所有包。
- `go test -mod=readonly ./... -count=1` 全部通过。

## Go 单元测试

```powershell
go test -mod=readonly ./...
```

- `ai`：供应面契约（只有两个 provider、三个接口、无内置目录、无内置 OAuth）、目录记录身份函数、Anthropic 文本与工具流、OpenAI completions 文本与工具流、OpenAI Responses 流。
- `internal/codingagent`：`--provider openai|anthropic` 配合原始模型 ID、可选的 `openai/<id>`/`anthropic/<id>` 前缀、未指定 provider 时的接口选择，以及 thinking 后缀与 `--thinking`。
- `internal/gcpolicy`：Go 1.20 指标选择、错误类型保护、目标下限计算、GOGC 让行。
- `internal/gosdkbundle`：嵌入的 Go SDK bundle 包含源码导入的所有内部包，`go.mod` 无 replace 或 shim 依赖，staging hash 与打包内容一致。
- `internal/wintoken`：`CurrentUser` 与 `OpenProcessToken` 路径返回同一用户 SID（Windows 7 回退路径）。
- `internal/jsstring`：UTF-16 单元计数与 ASCII 前缀扫描。

## 主机行为测试

```powershell
$env:PIG_BIN = ".\pig-win7-test.exe"
python -I test\win7\run_cases.py --out test\win7\runs\<时间戳>
python -I test\win7\verify_trajectory.py test\win7\runs\<时间戳>
python -I test\win7\run_provider_config.py
```

`run_cases.py` 运行 52 个行为用例，另有三个工具文件断言与会话文件/导出检查，覆盖：

- faux 流式文本、工具循环、校验错误、控制字符清理、并行读取、自动重试；
- bash、read、write、edit、grep、find、ls、路径解析、图片 MIME/缩放、长输出截断、含空格路径；
- JSON 模式事件内容、partialResult、工具退出码、自动重试事件序列；
- 文件参数、提示模板、模型回退警告与恢复；
- 会话（`--session-id`、`--session-dir`、导出）与 RPC malformed input、状态设置命令；
- CLI version、help、diagnose、status、MCP/Piglet/Package 列表与错误路径；
- Go 扩展：`pig extension init`、`pig install --validate-only`、`-e` 加载在 Go 1.20 下成功。

结果：全部通过。轨迹检查 12/12 通过，包括 15 个事件（文本）、28 个事件（工具循环，三个用例）与 24 个事件（连接关闭重试）的精确序列，以及工具 `exit_code`/`isError` 与 partialResult 内容。

`run_provider_config.py` 在本地启动 SSE 服务，`models.json` 只写 OpenAI/Anthropic 的 provider 连接信息，不列模型，验证：

- `--provider openai --model <原始 ID>`；
- `--provider anthropic --model <原始 ID>`；
- 两个接口都配置且未指定 provider 时默认 OpenAI；
- 只配置 Anthropic 且未指定 provider 时选择 Anthropic；
- 可选的 `openai/<id>` / `anthropic/<id>` 前缀。

结果：6/6 通过。

## Windows 7 虚拟机

最终二进制（SHA-256 `355f6a2a...`）在 Windows 7 SP1 x64 VMware guest（`6.1.7601`）中通过 PiG 的 VM 测试工具运行。

- 详细套件，run `20261206-163857`：60 个测试通过，0 失败。覆盖 faux 场景、全部内置工具、JSON 事件内容、重试、会话与导出、图片、提示模板、回退、CLI 命令与 RPC。报告：`docs/evidence/win7-detailed-report.json`。
- 交互式 TUI，run `20261206-164125-tui`：ConEmu；4 步通过，0 失败，1 步按已知 Win7 SendKeys 限制跳过（`arrow-navigation`，缺少箭头字形）。报告：`docs/evidence/win7-tui-report.json`。

## 静态分析说明

`go build ./...` 与 `go test ./...` 通过。`go vet` 仍会报告 Go 1.20 continuation shim（`ai/continuation.go`、`ai/stream_observation.go`）中的不可达语句：PiGo 移植在同步早退返回之后保留了原始协程实现。这些语句从不执行，不属于本构建使用的代码路径。

## 本环境未验证

- 真实的 OpenAI/Anthropic API 调用。HTTP 测试使用本地 SSE 服务复现请求/响应形状。
- 物理 Windows 7 机器；guest 是 VMware Workstation 虚拟机。
- Windows 7 conhost 本身不解析 VT；TUI 通过 ConEmu 验证。ANSICON 未测试。
- OAuth 登录流程按产品范围移除，未做回归验证。
