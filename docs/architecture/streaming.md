# 流式事件

Pi 的供应流是 JavaScript 异步生成器，await 被建模为 continuation turn 与微任务暂停。Go 1.20 的 `iter.Pull` 基于 goroutine，无法在不死锁的情况下复现这些 turn。

本构建的处理：

- OpenAI completions、OpenAI Responses、Anthropic Messages 都在 provider turn 内同步读取并解析 HTTP 响应体。
- 事件顺序、内容、停止原因、用量、工具调用、错误与重试与 Pi 一致。
- 两次交付之间的微任务 tick 数不复现；这是 Windows 7 构建的已知差异 W1，见 [差异文档](../reference/divergences.md)。

回归测试：

- `TestAnthropicMessagesStreamsThePublicAnswer`
- `TestAnthropicMessagesStreamsToolUse`
- `TestOpenAICompletionsStreamsTextAndToolCall`
- `TestOpenAIResponsesStreamsThePublicAnswer`
- `test/win7/verify_trajectory.py` 的事件序列检查
