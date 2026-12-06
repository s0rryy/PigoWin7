# Windows 7 构建的差异

以下差异是本构建相对上游 Pi 的有意选择。每条都说明可观察影响、当前不能移除的原因，以及移除条件。

## W1 Go 1.20 下供应流同步解析

**差异。** Anthropic Messages、OpenAI Responses 与 OpenAI completions 的供应流在 provider turn 内同步读取并解析 HTTP 响应体。Pi 运行在 Node 上，会把 body 读取与 Promise 反应交错执行。事件顺序、事件负载、停止原因、用量、工具调用、错误与重试都保持一致；两次交付之间的微任务 tick 数不一致。

**原因。** Go 1.20 是最后一个能在 Windows 7 上运行的工具链，它的 `iter.Pull` shim 基于 goroutine。Pi 的异步生成器所依赖的 continuation turn 在 body 读取暂停时会死锁。PiGo 已经把 OpenAI completions 改为同步路径，本构建把 Anthropic Messages 与 OpenAI Responses 也改为同步。回归测试是 `TestAnthropicMessagesStreamsThePublicAnswer`、`TestAnthropicMessagesStreamsToolUse` 与 `TestOpenAIResponsesStreamsThePublicAnswer`。

**移除条件。** 出现一个能在 Windows 7 上运行、并提供 continuation executor 所需运行时协程语义的 Go 工具链，或放弃 Windows 7 支持并改用当前 Go。

## W2 供应层只保留 OpenAI 与 Anthropic

**差异。** 只保留两个通用 provider 接口：OpenAI（默认 Chat Completions）与 Anthropic（Messages）。Google、Azure、Mistral、GitHub Copilot、Amazon Bedrock、Cloudflare、OpenAI Codex 的供应实现、模型数据、OAuth 流程与 AWS 依赖都已删除。llama.cpp 内置扩展也已删除。

**原因。** 产品范围限定为 OpenAI 与 Anthropic 的公共接口。`test-faux` 只在测试环境变量下存在。Radius 网关仍可被显式 `models.json` 配置为 inert 机制，但不是内置供应预设。

**移除条件。** 产品负责人扩大供应范围，并从 PiGo 恢复相应实现、目录与测试。

## W3 不内置模型目录

**差异。** 本构建不预设任何模型。模型 ID 由用户直接指定，例如 `gpt-4o`、`claude-sonnet-4-5`；`--provider` 选择接口，未指定时按已配置的唯一接口或默认 OpenAI。没有匹配目录时，模型使用接口默认值：128K 上下文、16K 最大输出、纯文本输入、支持工具调用、无推理能力、费用为零。模型 ID 原样发送给 API；原始模型 ID 不含 `/`，带 `/` 且前缀不是 `openai`/`anthropic` 时按未知模型报错。

`--list-models` 只列出 `models.json` 或扩展注册的模型；直接指定的模型 ID 不需要出现在列表中。

**原因。** 用户要求不预设模型清单，改为使用 OpenAI/Anthropic 接口本身规定的模型 ID。没有目录就无法知道每个模型的推理能力、上下文、价格与图像能力，因此使用保守默认值；需要精确值时可通过 `models.json` 的 `models` 或 `modelOverrides` 覆盖。

**移除条件。** 产品负责人要求恢复上游模型目录。

## W4 不提供 OAuth 登录

**差异。** 登录只使用 API key。内置 OAuth provider 注册已清空，`/login` 只显示 API key 登录，不再出现浏览器回调或设备码流程。之前保存的 OAuth 凭据不会被本构建创建或刷新。通用 OAuth 注册 API 仍保留在扩展接口中，但本构建的登录入口不展示 OAuth。

**原因。** 用户明确不需要 OAuth 登录流程。OpenAI/Anthropic 的公共 API key 已足够覆盖本构建的供应范围。

**移除条件。** 产品负责人要求恢复 OAuth 登录，并从 PiGo 恢复内置流程与登录入口。

## W5 Windows 7 TUI 需要支持 VT 的终端

**差异。** Windows 7 自带 conhost 不解析交互式 TUI 使用的 ANSI/VT 序列。打印模式（`pig -p`）与 JSON 模式不受影响，并已在 Windows 7 虚拟机中完整测试。TUI 在 ConEmu/ANSICON 中可正常显示。

**原因。** 是终端缺少 VT 支持，不是程序行为差异。上游 Pi 同样假设终端支持 VT。

**移除条件。** 不适用；在 Windows 7 上使用支持 VT 的终端。

## W6 Go 扩展使用 Go 1.20

**差异。** `pig extension init` 生成的 Go 扩展 `go.mod` 声明 `go 1.20`；`pig install` 与 `-e` 构建的 packed-cell workspace 与 runner 也使用 `go 1.20` 和 Go 1.20 可用的标准库。上游 Pi 声明当前 Go 版本（1.26），生成的 runner 可能使用更新的标准库包。

**原因。** Windows 7 只能运行 Go 1.20，扩展作者需要能在同一台机器上构建扩展。SDK 源码与生成的 runner 都按 1.20 编写。已用 `pig extension init`、`pig install --validate-only` 与 `-e` 加载验证。

**移除条件。** 构建改用能在 Windows 7 上运行且支持上游语言下限的 Go 工具链。
