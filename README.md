# PiGo-Win7

PiGo-Win7 是面向 Windows 7 SP1 x64 的 Go 代码库，源自 [PiGo](https://github.com/MichaelKinsy/PiG)（[Pi](https://github.com/earendil-works/pi) 的 Go 移植）。Agent 循环、工具、会话、事件流、扩展宿主与 CLI 保持 Pi 的可观察行为；模型供应层只保留 OpenAI 与 Anthropic 的公共 API 接口。

## 范围

- 目标平台：`windows/amd64`、Windows 7 SP1 x64。
- 工具链：Go 1.20.14。它是最后一个可以在 Windows 7 上运行的 Go 版本。
- 模型供应层只保留三个公共接口：
  - `anthropic-messages`
  - `openai-completions`
  - `openai-responses`
- 不内置任何模型目录。模型 ID 直接按 OpenAI/Anthropic 接口规定的名称传给 API，例如 `openai/gpt-4o`、`openai-responses/gpt-5`、`anthropic/claude-sonnet-4-5`。
- 不包含 OAuth 登录流程。登录只使用 API key。
- `test-faux` 仅在 `PIG_TEST_FAUX=1` 时作为测试供应器存在。
- 源码只包含 `cmd/pig` 在 `windows/amd64` 上实际编译的文件，没有其他操作系统或架构的适配代码。

## 构建

安装 Go 1.20.14，确认 `go version` 输出 `go1.20.x`，然后执行：

```powershell
$env:GOTOOLCHAIN = "local"
go build -mod=readonly -buildvcs=false -trimpath -ldflags "-s -w" -o pig-win7-amd64.exe ./cmd/pig
```

也可以使用脚本，它会先检查工具链版本：

```powershell
.\build-win7.ps1
```

不要运行 `go mod tidy`，也不要用 `-mod=mod` 构建。依赖版本固定为可在 Go 1.20 下编译的版本；`Microsoft/go-winio` 和 `golang.org/x/sys` 以 `go 1.20` 模块形式放在 `third_party/vendor/`。

## 配置 API key 与模型

API key 可以来自环境变量：

```powershell
$env:OPENAI_API_KEY = "..."
$env:ANTHROPIC_API_KEY = "..."
```

然后直接指定接口和模型 ID：

```powershell
.\pig-win7-amd64.exe -p --model openai/gpt-4o "用一句话介绍 Go"
.\pig-win7-amd64.exe -p --model openai-responses/gpt-5 "用一句话介绍 Go"
.\pig-win7-amd64.exe -p --model anthropic/claude-sonnet-4-5 "用一句话介绍 Go"
```

规则：

- `openai/<id>` 默认使用 `openai-completions`。
- `openai-completions/<id>` 显式选择 Chat Completions。
- `openai-responses/<id>` 显式选择 Responses。
- `anthropic/<id>` 和 `anthropic-messages/<id>` 使用 Anthropic Messages。

`--provider openai --model <id>` 与 `--model openai/<id>` 等价。没有 provider 前缀的裸模型 ID 无法判断供应商，会返回错误。

模型 ID 会原样发送到 API，因此可以使用 OpenAI/Anthropic 当前提供的任意模型。没有内置目录时，`--list-models` 只列出 `models.json` 或扩展注册的模型；这不影响直接指定模型 ID。

如需覆盖接口地址、默认 API 或请求头，可以创建 `models.json`（默认位于 `%USERPROFILE%\.pig\models.json`，或 `PIG_CODING_AGENT_DIR` 指向的目录）。这里只需要 provider 连接信息，不需要列出模型：

```json
{
  "providers": {
    "openai": {
      "baseUrl": "https://api.openai.com/v1",
      "apiKey": "$OPENAI_API_KEY",
      "api": "openai-completions"
    },
    "anthropic": {
      "baseUrl": "https://api.anthropic.com",
      "apiKey": "$ANTHROPIC_API_KEY"
    }
  }
}
```

`apiKey` 支持 `$NAME` 环境变量和 `!command` 两种写法。选择 Responses 请在命令行使用 `openai-responses/<id>` 前缀；provider 级 `api` 只用于 `models.json` 中列出或扩展注册的模型。

## 测试

Go 单元测试：

```powershell
go test -mod=readonly ./...
```

行为测试使用测试供应器 `test-faux`。它覆盖流式文本与工具调用、JSON 事件轨迹、全部内置工具、会话与导出、RPC、图片、提示模板、模型回退和 CLI 错误路径：

```powershell
$env:PIG_BIN = ".\pig-win7-amd64.exe"
python -I test\win7\run_cases.py
python -I test\win7\verify_trajectory.py test\win7\runs\<时间戳>
```

供应接口测试不依赖外部网络。它在本地启动 SSE 服务，通过 `models.json` 只配置 provider 连接，然后分别验证三个公共接口：

```powershell
python -I test\win7\run_provider_config.py
```

`bash` 工具需要 PATH 中有 `bash.exe`。find 工具会从 `--version` 输出确认 `fd` 的身份；fd 10.5 无法在 Windows 7 启动，fd 8.7 可以。

## Windows 7 注意事项

- Windows 7 自带 conhost 不解析 ANSI/VT 序列。交互式 TUI 请在 ConEmu/ANSICON 中运行，或使用 `pig -p` 打印模式。
- `pig --mode rpc --listen` 使用 AF_UNIX，Windows 只从 Windows 10 1803 起提供。标准输入输出的 RPC 可用。
- bash 工具需要 Git Bash 或兼容的 BusyBox-w32；find 工具需要 Win7 可运行的 `fd.exe`。
- `internal/wintoken` 在伪句柄失败时改用 `OpenProcessToken`，这是 Windows 7 的必需路径。
- `internal/gcpolicy` 只读取 Go 1.20 实际发布的运行时指标。

## 文档与验证

- [验证记录](docs/VERIFICATION.md)：构建、单元测试、主机行为测试、Windows 7 虚拟机与 ConEmu TUI 结果。
- [移植说明](docs/PORT-NOTES.md)：代码裁剪、Go 1.20 回移、模型接口、SDK bundle 与依赖说明。
- [Windows 7 差异](docs/DIVERGENCES-WIN7.md)：与上游 Pi 的有意差异及移除条件。
- [来源](docs/project/PROVENANCE.md)：上游版本、版权与许可。

## 来源与许可

- 上游 Pi 版本：`1.7.0`（`v1.7.0`，commit `fb0fe823539f6d04850f6e34748c01f01f212e1f`）。
- 上游版权：Copyright (c) 2025 Mario Zechner，MIT 许可。
- PiGo 最初由 Hewlett Packard Enterprise 开发。
- 本仓库不是 Pi 的官方项目，Pi 维护者未对其背书。
- 完整许可见 `LICENSE`、`NOTICE`、`LICENSES/` 和 `THIRD_PARTY_NOTICES.md`。
