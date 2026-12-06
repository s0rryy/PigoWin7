# 配置

## API key

```powershell
$env:OPENAI_API_KEY = "..."
$env:ANTHROPIC_API_KEY = "..."
```

也可以使用 `models.json` 的 `apiKey`，支持 `$NAME` 环境变量与 `!command` 两种写法。

## 模型 ID

```powershell
.\pig-win7-amd64.exe -p --provider openai --model gpt-4o "..."
.\pig-win7-amd64.exe -p --provider anthropic --model claude-sonnet-4-5 "..."
```

- `--model` 是 API 规定的原始模型 ID，原样发送。
- 原始模型 ID 不含 `/`。
- `--model openai/<id>` / `anthropic/<id>` 是可选写法。
- 省略 `--provider` 时，只配置了一个接口就使用它，否则默认 OpenAI。

## models.json

默认位置为 `%USERPROFILE%\.pig\models.json`，或 `PIG_CODING_AGENT_DIR` 指向的目录。只需要 provider 连接信息：

```json
{
  "providers": {
    "openai": {
      "baseUrl": "https://api.openai.com/v1",
      "apiKey": "$OPENAI_API_KEY"
    },
    "anthropic": {
      "baseUrl": "https://api.anthropic.com",
      "apiKey": "$ANTHROPIC_API_KEY"
    }
  }
}
```

provider 级 `api` 只作用于显式列出的模型或扩展注册的模型；通用接口默认使用 Chat Completions。需要覆盖上下文、价格、图像能力或使用 Responses API 时，再添加 `models` 条目。

## 模型列表

`--list-models` 只列出 `models.json` 或扩展注册的模型。没有内置目录，直接指定模型 ID 不需要出现在列表中。
