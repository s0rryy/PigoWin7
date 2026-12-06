# 主机测试

测试脚本位于 `test/win7/`，测试数据位于 `test/win7/testdata/`。

## 前置条件

- Go 1.20.14。
- Python 3.12。
- `bash.exe` 在 `PATH` 中。
- `fd.exe` 在 `PATH` 中（Windows 7 上 fd 8.7）。
- 已构建的 `pig-win7-test.exe`，或通过 `PIG_BIN` 指定。

## 脚本

- `run_cases.py`：52 个行为用例，覆盖流式文本、工具循环、全部内置工具、JSON 事件、重试、会话/导出、RPC、图片、提示模板、模型回退与 CLI 错误；另做工具文件断言。
- `verify_trajectory.py`：核对 JSON 事件序列、工具 `exit_code`/`isError` 与 partialResult。
- `run_provider_config.py`：本地 SSE 服务，验证两个通用接口、原始模型 ID、默认接口选择与可选前缀。

## 运行

```powershell
$env:PIG_BIN = ".\pig-win7-test.exe"
python -I test\win7\run_cases.py --out test\win7\runs\<时间戳>
python -I test\win7\verify_trajectory.py test\win7\runs\<时间戳>
python -I test\win7\run_provider_config.py
```
