# 来源与许可

本仓库是面向 Windows 7 的 Pi 行为 Go 实现，基于 Pi 的 Go 移植代码整理。

- 上游 Pi 版本：`1.7.0`（发布标签 `v1.7.0`，commit `fb0fe823539f6d04850f6e34748c01f01f212e1f`）。
- 上游版权：Copyright (c) 2025 Mario Zechner，MIT 许可。
- 具体版权与许可文本见 `NOTICE`、`LICENSE`、`LICENSES/` 与 `THIRD_PARTY_NOTICES.md`。

本树只包含 `cmd/pig` 在 `windows/amd64` 上编译的生产源码、Windows 7 改动和测试方案，不包含上游镜像、一致性测试框架或文档网站。模型供应层只保留 OpenAI 与 Anthropic 的通用接口，不包含内置模型目录。

本项目不是 Pi 的官方项目，Pi 维护者未对其背书。
