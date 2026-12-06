# 模型供应层

## 两个通用接口

本构建只保留两个 provider 接口：

| 接口 | 默认 API | 说明 |
| --- | --- | --- |
| `openai` | `openai-completions` | OpenAI 通用接口 |
| `anthropic` | `anthropic-messages` | Anthropic Messages |

`openai-responses` 实现仍保留给 `models.json` 或扩展显式声明的模型；它不是单独的通用接口，也没有模型预设。

## 模型 ID

- `--model` 接收 API 规定的原始模型 ID，例如 `gpt-4o`、`claude-sonnet-4-5`，原样发送给 API。
- 原始模型 ID 不含 `/`。带 `/` 且前缀不是 `openai`/`anthropic` 时按未知模型报错。
- `--model openai/<id>` / `anthropic/<id>` 是可选的显式写法。
- 没有目录时，模型使用保守默认值：128K 上下文、16K 最大输出、纯文本输入、支持工具调用、无推理能力、费用为零。

## 接口选择

`--provider openai|anthropic` 选择接口。省略时：

1. 只配置了一个接口的 API key 或 provider 连接，就使用它。
2. 否则默认 OpenAI。

## 认证与目录

- 登录只使用 API key。内置 OAuth provider 注册与登录入口已移除。
- `models.json` 只需要 provider 连接信息（`baseUrl`、`apiKey`、请求头），不需要列出模型。
- `--list-models` 只列出 `models.json` 或扩展注册的模型；直接指定模型 ID 不依赖列表。
- `test-faux` 只在 `PIG_TEST_FAUX=1` 时注册。
- Radius 网关只在 `models.json` 显式配置时使用，不是内置预设。
