# 文档

本目录按用途划分。关键文档使用中文，代码标识符、命令与协议字段保持原文。

## 架构

- [总览](architecture/overview.md)：代码裁剪、Go 1.20、目录结构、依赖。
- [模型供应层](architecture/providers.md)：两个通用接口、原始模型 ID、认证与目录策略。
- [流式事件](architecture/streaming.md)：Go 1.20 下的同步供应流与事件顺序。
- [ai 包结构](../ai/README.md)：`ai` 包的文件划分与新增代码规则。

## 使用指南

- [构建](guides/build.md)：工具链、可复现构建、生成文件。
- [配置](guides/configuration.md)：API key、模型 ID、models.json。
- [Windows 7](guides/windows7.md)：终端、bash/fd、RPC 与运行时兼容。

## 测试

- [验证记录](testing/verification.md)：当前构建的测试结果与已知限制。
- [主机测试](testing/host.md)：本机行为、轨迹与接口测试。
- [Windows 7 虚拟机测试](testing/windows7-vm.md)：VM 清单、fixtures、ConEmu TUI 测试。

## 参考

- [与 Pi 的差异](reference/divergences.md)：w编号、可观察影响、移除条件。
- [来源与许可](reference/provenance.md)：上游版本、版权、许可边界。
