# ai 包结构

`ai` 是模型协议与供应接口的核心包。Go 的包边界由目录决定，把这里的文件直接移入子目录会生成新的包，并要求把大量内部类型、回调和并发状态导出。本仓库因此采用**按域整合**：同一领域的实现放在一个文件里，文件名直接说明职责；只有平台/构建标签文件保持独立。

## 文件划分

| 领域 | 文件 | 内容 |
| --- | --- | --- |
| 公共类型 | `types.go`、`doc.go`、`errors.go`、`compat.go`、`registry.go` | 模型、消息、事件、选项、错误与注册表 |
| Provider 接口 | `provider.go` | 两个通用 provider、认证、模型合成、API 注册与派发 |
| OpenAI | `openai.go`、`openai_responses.go`、`openai_codex.go` | Chat Completions、Responses、Codex 实现 |
| Anthropic | `anthropic.go`、`anthropic_federation.go`、`anthropic_threads.go` | Messages、联邦认证、消息线程 |
| 模型 | `models.go`、`models_runtime.go`、`models_store.go` | 模型定义、运行时、模型存储 |
| 认证 | `auth.go`、`credentials.go`、`auth_revision_windows.go` | API key、凭据存储、凭据解析 |
| 流与事件 | `stream.go`、`pull.go` | 事件流、continuation、SSE 工具 |
| 传输 | `transport.go`、`request_body_jsonv1.go`、`socket_read_other.go` | HTTP、Node 流、SSE、socket |
| 消息 | `messages.go`、`assistant.go`、`toolflow.go` | 消息转换、assistant 状态、工具调用流程 |
| 序列化 | `json.go`、`js.go` | JSON/WTF-8、JavaScript 语义辅助 |
| 其他供应 | `classifier.go`、`images.go`、`faux.go`、`radius.go`、`oauth.go` | 分类/图片接口、测试供应器、Radius 网关、OAuth 扩展 API |
| 辅助 | `identity.go`、`misc.go`、`zstd_codex.go`、`user_agent_windows.go` | 身份、杂项、平台/构建标签文件 |

## 规则

- 新代码放入现有领域文件；只有出现独立构建标签或生成文件时才新增文件。
- 不按模型名或供应平台新建预设目录；模型目录保持为空，模型 ID 由接口直接接收。
- 平台相关代码使用 `_windows.go` 或 `//go:build` 后缀，并保持独立。
- `ai` 内部测试与行为测试位于 `test/win7/`；包级契约测试放在 `ai/*_test.go`。
