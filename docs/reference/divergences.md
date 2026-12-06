# 与 Pi 的差异

以下差异是 Windows 7 构建的有意选择。每条给出可观察影响、原因与移除条件。

## W1 Go 1.20 下供应流同步解析

**差异。** Anthropic Messages、OpenAI Responses 与 OpenAI completions 在 provider turn 内同步读取并解析 HTTP 响应体。事件顺序、负载、停止原因、用量、工具调用、错误与重试保持一致；微任务 tick 数不一致。

**原因。** Go 1.20 的 `iter.Pull` shim 基于 goroutine，Pi 的 continuation turn 在 body 读取暂停时会死锁。

**移除条件。** 出现能在 Windows 7 上运行且提供所需协程语义的 Go 工具链，或放弃 Windows 7 支持。

## W2 只保留 OpenAI 与 Anthropic

**差异。** 只保留两个通用 provider 接口：OpenAI（默认 Chat Completions）与 Anthropic（Messages）。其他供应实现、模型数据、OAuth 流程与 AWS 依赖已删除；llama.cpp 内置扩展已删除。

**原因。** 产品范围限定为 OpenAI 与 Anthropic 的公共接口。`test-faux` 只在测试环境变量下存在；Radius 网关只在 `models.json` 显式配置时使用。

**移除条件。** 产品负责人扩大供应范围，并从上游移植恢复相应实现与测试。

## W3 不内置模型目录

**差异。** 不预设任何模型。模型 ID 由用户直接指定，例如 `gpt-4o`、`claude-sonnet-4-5`；`--provider` 选择接口，未指定时按已配置的唯一接口或默认 OpenAI。没有目录时使用保守默认值：128K 上下文、16K 最大输出、纯文本输入、支持工具调用、无推理能力、费用为零。原始模型 ID 不含 `/`。

**原因。** 使用 OpenAI/Anthropic 接口本身规定的模型 ID。需要精确能力与价格时通过 `models.json` 的 `models` 或 `modelOverrides` 覆盖。

**移除条件。** 产品负责人要求恢复上游模型目录。

## W4 不提供 OAuth 登录

**差异。** 登录只使用 API key。内置 OAuth provider 注册与登录入口已移除；通用 OAuth 扩展 API 保留，但登录入口不展示。

**原因。** 用户不需要 OAuth 登录流程；OpenAI/Anthropic 的 API key 覆盖本构建的供应范围。

**移除条件。** 产品负责人要求恢复 OAuth 登录。

## W5 Windows 7 TUI 需要支持 VT 的终端

**差异。** Windows 7 conhost 不解析交互式 TUI 的 ANSI/VT 序列。打印模式与 JSON 模式不受影响；TUI 在 ConEmu/ANSICON 中可正常显示。

**原因。** 终端缺少 VT 支持，不是程序行为差异。

**移除条件。** 不适用；在 Windows 7 上使用支持 VT 的终端。

## W6 Go 扩展使用 Go 1.20

**差异。** `pig extension init` 生成的 `go.mod` 声明 `go 1.20`；packed-cell workspace 与 runner 使用 Go 1.20 和可用标准库。

**原因。** Windows 7 只能运行 Go 1.20，扩展作者需要能在同一台机器上构建扩展。

**移除条件。** 构建改用能在 Windows 7 上运行且支持上游语言下限的 Go 工具链。
