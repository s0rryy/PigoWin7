# 验证记录

验证日期：2026-12-06。工具链：Go 1.20.14 `windows/amd64`。

## 构建

```powershell
$env:GOTOOLCHAIN = "local"
go build -mod=readonly -buildvcs=false -trimpath -ldflags "-s -w" -o pig-win7-amd64.exe ./cmd/pig
```

- `go version -m pig-win7-amd64.exe` 报告 `go1.20.14`。
- SHA-256：`8d59d238a882385d69d4b6d2e62f52c3d339da26c7a6a3b2c9ab6004b360110e`。
- `go build -mod=readonly ./...` 与 `go test -mod=readonly ./... -count=1` 通过。

## 单元测试

- `ai`：供应面契约、记录路径、Anthropic 文本/工具流、OpenAI completions 文本/工具流、OpenAI Responses 流。
- `internal/codingagent`：原始模型 ID、provider 选择、thinking 后缀。
- `internal/gcpolicy`、`internal/wintoken`、`internal/gosdkbundle`、`internal/jsstring`：Windows 7 运行时与 SDK bundle 契约。

## 主机测试

- 行为测试 52 个用例加三个工具文件断言与会话/导出检查。
- 轨迹检查 12 项：15、28、28、28、24 个事件的精确序列。
- 供应接口测试 6 项：`--provider` 两个接口、默认选择、仅配置 Anthropic、可选前缀。

主机测试使用 `test-faux` 与本地 SSE 服务，不访问外部网络。

## Windows 7 虚拟机

- 详细套件（run `20261206-172522`）：60 个测试通过，0 失败。
- ConEmu TUI（run `20261206-172916-tui`）：4 步通过，0 失败，1 步按已知 Win7 SendKeys 箭头字形限制跳过。

测试方案与清单见 [Windows 7 虚拟机测试](windows7-vm.md)，原始报告见 [evidence](evidence/)。

## 已知限制

- 未使用真实 OpenAI/Anthropic 凭证调用 API；HTTP 测试使用本地 SSE 服务复现请求/响应形状。
- 未在物理 Windows 7 机器上验证；VMware guest 为 Windows 7 SP1 x64（6.1.7601）。
- Windows 7 conhost 不支持 VT；TUI 通过 ConEmu 验证。ANSICON 未测试。
