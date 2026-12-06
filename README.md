# PiGo-Win7

面向 Windows 7 SP1 x64 的 Go 模型编码助手，行为对齐 [Pi](https://github.com/earendil-works/pi)。模型层只有两个通用接口：OpenAI 与 Anthropic。没有内置模型目录，也没有 OAuth 登录。

## 快速开始

需要 Go 1.20.14，这是最后一个能在 Windows 7 上运行的 Go 版本。

```powershell
$env:GOTOOLCHAIN = "local"
go build -mod=readonly -buildvcs=false -trimpath -ldflags "-s -w" -o pig-win7-amd64.exe ./cmd/pig
```

配置 API key：

```powershell
$env:OPENAI_API_KEY = "..."
$env:ANTHROPIC_API_KEY = "..."
```

选择接口并传入 API 规定的原始模型 ID：

```powershell
.\pig-win7-amd64.exe -p --provider openai --model gpt-4o "用一句话介绍 Go"
.\pig-win7-amd64.exe -p --provider anthropic --model claude-sonnet-4-5 "用一句话介绍 Go"
```

省略 `--provider` 时，只配置了一个接口就使用它，否则默认 OpenAI。原始模型 ID 不含 `/`，会原样发送给 API。

## 测试

```powershell
go test -mod=readonly ./...
$env:PIG_BIN = ".\pig-win7-test.exe"
python -I test\win7\run_cases.py
python -I test\win7\verify_trajectory.py test\win7\runs\<时间戳>
python -I test\win7\run_provider_config.py
```

Windows 7 虚拟机与 ConEmu TUI 测试见 [test/win7/vm](test/win7/vm/README.md)。

## 文档

- [文档索引](docs/README.md)
- [构建](docs/guides/build.md) · [配置](docs/guides/configuration.md) · [Windows 7](docs/guides/windows7.md)
- [验证记录](docs/testing/verification.md)
- [与 Pi 的差异](docs/reference/divergences.md)

## 许可

上游 Pi 版本 `1.7.0`。版权与许可见 `LICENSE`、`NOTICE`、`LICENSES/` 和 `THIRD_PARTY_NOTICES.md`。本项目不是 Pi 的官方项目，Pi 维护者未对其背书。
