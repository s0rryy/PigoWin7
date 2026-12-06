# Windows 7 测试

主机测试与 Windows 7 虚拟机测试都位于本目录。

## 主机测试

需要 Go 1.20.14、Python 3.12、`bash.exe` 与 Win7 可运行的 `fd.exe`。

```powershell
$env:PIG_BIN = ".\pig-win7-test.exe"
python -I test\win7\run_cases.py --out test\win7\runs\<时间戳>
python -I test\win7\verify_trajectory.py test\win7\runs\<时间戳>
python -I test\win7\run_provider_config.py
```

- `run_cases.py`：52 个行为用例、三个工具文件断言与会话/导出检查。
- `verify_trajectory.py`：JSON 事件序列、工具结果与 partialResult 检查。
- `run_provider_config.py`：两个通用接口、原始模型 ID 与默认接口选择。

测试数据在 `testdata/`，运行日志在 `runs/`（不进入 Git）。

## 虚拟机测试

VMware 清单、ConEmu TUI、fixtures 与操作说明见 [vm/README.md](vm/README.md) 和 [Windows 7 虚拟机测试](../../docs/testing/windows7-vm.md)。

主机测试的详细说明见 [docs/testing/host.md](../../docs/testing/host.md)，验证结果见 [docs/testing/verification.md](../../docs/testing/verification.md)。
