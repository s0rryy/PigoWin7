<!--
SPDX-License-Identifier: MIT
-->

# 来源

本仓库是 PiGo 的 Windows 7 产品构建。PiGo 是 [Pi](https://github.com/earendil-works/pi) 的 Go 移植。

- 上游 Pi 版本：`1.7.0`（发布标签 `v1.7.0`，commit `fb0fe823539f6d04850f6e34748c01f01f212e1f`）。
- 上游版权：Copyright (c) 2025 Mario Zechner，MIT 许可。
- PiGo 版权与许可：见 `NOTICE` 与 `LICENSE`。

本树包含 `cmd/pig` 在 `windows/amd64` 上编译的生产源码、`docs/PORT-NOTES.md` 描述的 Windows 7 改动，以及 `docs/DIVERGENCES-WIN7.md` 记录的有意差异。模型供应层只保留 OpenAI 与 Anthropic 的三个公共 API 接口，不包含内置模型目录。

本树不包含 PiGo 的上游镜像、一致性测试框架、文档网站，也不包含二进制不链接的产品扩展包。`internal/stdlib/` 的 Go 标准库回移说明见 `docs/PORT-NOTES.md`。

PiGo 最初由 Hewlett Packard Enterprise 开发。PiGo 与本构建都不是 Pi 的官方项目，Pi 维护者未对其背书。
