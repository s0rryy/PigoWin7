# Windows 7 虚拟机测试

测试方案位于 `test/win7/vm/`，包括 VMware 非交互套件、ConEmu TUI 套件、清单与 fixtures。

## 文件

| 文件 | 用途 |
| --- | --- |
| `win7-vmtest.ps1` | 在 Win7 guest 中执行详细清单并收集结果 |
| `win7-detailed-tests.json` | 60 项详细测试 |
| `win7-smoke-tests.json` | 冒烟清单 |
| `win7-tui-test.ps1` | ConEmu TUI 测试 |
| `win7-tui-tests.json` | TUI 场景 |
| `fixtures/bin/` | Win7 可运行的 bash 与 fd |
| `conemu/` | ConEmu 安装包与配置 |
| `config.local.ps1.example` | 凭据模板 |

## 一次性准备

1. 在 Win7 guest 中创建管理员账户（示例）：

```bat
net user pigtest <密码> /add
net localgroup administrators pigtest /add
net user pigtest /expires:never
```

2. 复制 `config.local.ps1.example` 为 `config.local.ps1`，填入 `WIN7_USER` 与 `WIN7_PASS`。该文件被 `.gitignore` 排除。
3. 确认 VMware Tools 正常。虚拟机未启动时脚本会启动它。

## 运行

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File test\win7\vm\win7-vmtest.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File test\win7\vm\win7-tui-test.ps1
```

默认二进制为仓库根目录的 `pig-win7-amd64.exe`；可用 `-Exe` 覆盖。结果写入 `test/win7/vm/runs/<时间戳>/`，该目录不进入 Git。

## Fixtures

清单中的 `fixtureDirs` 相对清单目录解析：

- `..\testdata\tools`、`cli`、`clipboard`、`yaml-prompts`、`model-fallback`、`retry-pig-agent`、`rpc`：与主机测试共用。
- `fixtures\bin`：包含 Win7 可运行的 `bash.exe` 与 `fd.exe`。
- `conemu\conemu-win7.7z`：TUI 测试的 ConEmu 安装包。

## 结果

- 详细套件：60 项通过。
- TUI：4 步通过，1 步按已知 Win7 SendKeys 箭头字形限制跳过。
- 报告副本保存在 `docs/testing/evidence/`。
