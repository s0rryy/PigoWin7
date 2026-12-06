# Windows 7 虚拟机测试

在 VMware Workstation 的 Windows 7 SP1 x64 guest 中运行 `pig-win7-amd64.exe`，收集详细测试与 ConEmu TUI 结果。

## 一次性准备

1. 在 guest 中创建管理员账户：

```bat
net user pigtest <密码> /add
net localgroup administrators pigtest /add
net user pigtest /expires:never
```

2. 复制 `config.local.ps1.example` 为 `config.local.ps1`，填入 `WIN7_USER` 与 `WIN7_PASS`。该文件不进入 Git。
3. 确认 VMware Tools 正常。

## 运行

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File test\win7\vm\win7-vmtest.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File test\win7\vm\win7-tui-test.ps1
```

默认二进制为仓库根目录的 `pig-win7-amd64.exe`。可用 `-Exe` 指定其他二进制，`-Manifest` 指定其他清单。

## 文件

- `win7-vmtest.ps1`：非交互详细测试运行器。
- `win7-detailed-tests.json`：60 项详细测试。
- `win7-smoke-tests.json`：冒烟清单。
- `win7-tui-test.ps1`、`win7-tui-tests.json`：ConEmu TUI 测试。
- `fixtures/bin/`：Win7 可运行的 bash 与 fd。
- `conemu/`：ConEmu 安装包与配置。
- `parse_tui.py`、`check_tui.py`：TUI 屏幕还原与断言。
- `runs/`：运行结果（不进入 Git）。

测试数据从 `..\testdata\` 复制到 guest；fixtures 路径相对清单目录解析。详细说明见 [docs/testing/windows7-vm.md](../../../docs/testing/windows7-vm.md)。
