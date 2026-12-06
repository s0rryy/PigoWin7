# 移植说明

本代码库来自 PiGo 的 `go1.20-port` 分支，并裁剪为单一产品构建：Windows 7 x64、OpenAI 与 Anthropic 的公共 API 接口，以及 `cmd/pig` 在 `windows/amd64` 上实际编译的源码。

## 源码选择

只复制了 `cmd/pig` 在 `GOOS=windows GOARCH=amd64` 下的生产依赖闭包，以及这些包声明的嵌入资源。其他操作系统、其他架构、测试专用包、一致性测试框架、模型目录生成器和二进制不链接的 PiG 产品扩展包都没有复制。因为不存在其他平台的源码，也不需要构建标签在平台之间切换。

## Go 1.20 标准库回移

Go 1.20 是最后一个能在 Windows 7 上运行的 Go 版本。PiGo 的源码使用了一些更新的标准库包，因此这些实现作为本模块的普通包放在 `internal/stdlib/`：

| 包 | 来源 |
| --- | --- |
| `slices`、`maps`、`cmp`、`iter`、`weak` | Go 1.27 标准库，降到 Go 1.20 语法 |
| `slog` | Go 1.27 `log/slog`，替换 `log/internal` 与 `TextAppender` |
| `randv2` | Go 1.27 `math/rand/v2`，本地化 `chacha8rand` 与 `byteorder` |
| `jsontext`、`jsoninternal` | Go 1.27 `encoding/json/jsontext` 与二进制用到的内部辅助包 |
| `goversion`、`fips140` | Go 1.27 包与只保证编译的 FIPS 占位实现 |

根模块直接导入这些包。没有替换标准库导入路径，也没有按构建条件切换的第二套实现。SDK 模块（`extensions/sdk`）自带它使用的五个包，仍是可独立构建的模块。

`internal/compat` 保留为普通内部包，提供 `context.AfterFunc`、`sync.OnceValue`、`os.Root`、`runtime.Pinner` 等函数回移。它不是构建期替换。

## 模型供应层

- 只实现三个公共接口：`anthropic-messages`、`openai-completions`、`openai-responses`。
- 不内置任何模型目录。`GeneratedModels`、`GeneratedClassifierModels`、`GeneratedImageModels` 都是空切片；压缩模型记录也已删除。
- 模型 ID 由用户直接提供，并原样发送给 API。`ResolveCliModel` 与 `BuildModel` 在目录中没有匹配项时，为 OpenAI/Anthropic 合成带保守默认值的模型：128K 上下文、16K 最大输出、纯文本输入、支持工具调用。
- 接口前缀决定 API：
  - `openai/<id>` 默认 `openai-completions`；
  - `openai-completions/<id>` 与 `openai-responses/<id>` 显式选择 API；
  - `anthropic/<id>` 与 `anthropic-messages/<id>` 使用 Anthropic Messages。
- `models.json` 只需要 provider 连接信息（`baseUrl`、`apiKey`、请求头），不需要列出模型。provider 级 `api` 只作用于 `models.json` 列出或扩展注册的模型；命令行选择 Responses 使用 `openai-responses/<id>` 前缀。
- 登录只使用 API key。内置 OAuth provider 注册已清空，登录选项只包含 API key，不再出现浏览器/设备码 OAuth 流程。通用的 OAuth 注册 API 仍保留在扩展接口中，但本构建的登录入口不会展示 OAuth。
- 删除了 Google、Azure、Mistral、GitHub Copilot、Amazon Bedrock、Cloudflare、OpenAI Codex 的供应实现、模型数据与 AWS 依赖。llama.cpp 内置扩展也已删除。
- 测试供应器 `test-faux` 仅在 `PIG_TEST_FAUX=1` 时注册。
- Radius 网关仍作为显式 `models.json` 配置的 inert 机制保留，不是内置预设，也没有登录入口。

`GeneratedModel` 类型与转换代码保留，供 `models.json`、模型存储和扩展注册的目录行使用。`ResolveCatalogRecord` 现在直接返回 JSON 记录；没有内置行引用需要解析。

## Go 1.20 上的流式处理

Pi 的供应流是 JavaScript 异步生成器，其 await 被建模为 continuation turn 与微任务暂停。Go 1.20 的 `iter.Pull` 是 goroutine shim，无法在不死锁的情况下复现这些 turn。OpenAI completions 在 PiGo 中已经改为同步路径；本次移植把 Anthropic Messages 与 OpenAI Responses 也改为同步读取和解析：

- `ai/anthropic.go` 在 stream 的 turn 内同步读取并解析响应体，不再使用原生 body reader。
- `ai/openai_responses.go` 的非 Codex Responses 路径使用同步 SSE 解码器。
- `ai/openai.go` 保留 PiGo 的同步 completions 路径。

事件顺序、内容、停止原因、用量、工具调用和错误不变。差异只在于交付之间的微任务 tick 数，这在 Windows 7 上无法复现；记录为 `docs/DIVERGENCES-WIN7.md` 的 W1。

## Go 扩展

Go 扩展与主程序使用同一个 Go 1.20 工具链：

- `pig extension init` 生成的扩展 `go.mod` 声明 `go 1.20`。
- 生成的 packed-cell `go.mod` 声明 `go 1.20`，生成的 runner 不使用 Go 1.20 缺失的标准库包。
- 嵌入的 Go SDK bundle（`internal/gosdkbundle`）从同步后的 SDK 模块重新生成，包含 SDK 的 `internal/stdlib` 与 `internal/compat` 包。它的 `go.mod` 没有 shim 依赖或本地 replace，因此干净机器上也能构建。`TestBundleIsSelfContained` 会在缺少被导入包或 staging hash 不匹配时失败。
- `extensions/sdk` 仍是独立模块，可以在 Go 1.20 下执行 `go build ./...`。

## 依赖

`go.mod` 只要求二进制实际编译的模块。AWS SDK 及其本地副本已删除。`Microsoft/go-winio` 和 `golang.org/x/sys` 作为本地模块放在 `third_party/vendor/`，因为二进制使用了比最后支持 Go 1.20 的上游版本更新的 API，其 `go` 指令已降到 `1.20`。`extensions/sdk` 仍是嵌套模块，通过本地 `replace` 接入。

不要运行 `go mod tidy`：它会选择要求更新 Go 的版本。

## 生成文件

- `internal/gosdkbundle/sdk.zst` 与 `bundle_pack.go`：在仓库根目录运行 `go generate ./internal/gosdkbundle`。生成器需要 zstd 1.5.5，通过 `PIG_ZSTD` 指向该可执行文件。
- `extensions/sdk/bundle_embed.go` 与 `.gz/`：在 `extensions/sdk` 目录运行 `go generate`。
- 模型目录不再有内置数据，因此不需要运行模型目录生成器。
