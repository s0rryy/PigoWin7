# 架构总览

## 目标与范围

- 目标：`windows/amd64`、Windows 7 SP1 x64。
- 工具链：Go 1.20.14。
- 模型层：OpenAI 与 Anthropic 两个通用接口。没有内置模型目录；模型 ID 由接口直接接收。
- 源码：只包含 `cmd/pig` 在 `windows/amd64` 上编译的生产闭包，没有其他操作系统或架构的适配代码。

## 目录

| 目录 | 职责 |
| --- | --- |
| `agent/` | Agent 循环与消息执行 |
| `ai/` | 模型协议、供应接口、流式事件、认证（结构见 [ai/README.md](../../ai/README.md)） |
| `coding/` | 会话、模型运行时、扩展宿主、CLI |
| `internal/` | 内部服务、配置、平台辅助、Go 1.20 回移 |
| `tui/` | 终端界面与渲染 |
| `extensions/` | 扩展 SDK 与内嵌运行时 |
| `test/win7/` | 主机与 Windows 7 虚拟机测试 |
| `docs/` | 文档 |

## Go 1.20 回移

Go 1.20 缺少部分更新标准库包，其实现作为普通包放在 `internal/stdlib/`：

- `slices`、`maps`、`cmp`、`iter`、`weak`：Go 1.27 标准库，降到 Go 1.20 语法。
- `slog`、`randv2`、`jsontext`、`jsoninternal`：按二进制实际使用的范围移植。
- `goversion`、`fips140`：编译兼容实现。

`internal/compat` 提供 `context.AfterFunc`、`sync.OnceValue`、`os.Root` 等函数回移。它们是普通内部包，不是标准库路径替换。

## 依赖

`go.mod` 只要求二进制实际编译的模块。`Microsoft/go-winio` 与 `golang.org/x/sys` 作为本地模块放在 `third_party/vendor/`，`go` 指令为 1.20。`extensions/sdk` 是嵌套模块，通过本地 `replace` 接入。不要运行 `go mod tidy`。
