# Win7 测试工具

VM 测试的 PATH 会优先使用本目录。放置以下 Windows 7 可运行的工具：

- `bash.exe`：BusyBox-w32（GPLv2），上游 https://github.com/rmyorston/busybox-w32，许可证文本见 `LICENSE.busybox`。
- `fd.exe`：fd 8.7.0（MIT/Apache-2.0），上游 https://github.com/sharkdp/fd；许可证文本见仓库根目录 `LICENSES/`。fd 10.5 无法在 Windows 7 启动。

这些二进制是测试夹具，不进入产品运行时。替换版本时保留 Windows 7 可启动性。
