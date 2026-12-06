# 构建

## 工具链

- Go 1.20.14（`go version` 必须为 `go1.20.x`）。
- Windows 7 SP1 x64。
- Git Bash（运行构建脚本与自动化脚本）。

## 命令

```powershell
$env:GOTOOLCHAIN = "local"
go build -mod=readonly -buildvcs=false -trimpath -ldflags "-s -w" -o pig-win7-amd64.exe ./cmd/pig
```

或运行脚本，它会先检查 Go 版本：

```powershell
.\build-win7.ps1
```

`-buildvcs=false` 让二进制哈希不随 Git 提交变化，构建可复现。

## 依赖规则

- 不要运行 `go mod tidy`，也不要用 `-mod=mod` 构建。
- `Microsoft/go-winio` 与 `golang.org/x/sys` 位于 `third_party/vendor/`，`go` 指令为 1.20。
- `extensions/sdk` 是嵌套模块，通过本地 `replace` 接入。

## 生成文件

- Go SDK bundle：在仓库根目录运行 `go generate ./internal/gosdkbundle`。生成器需要 zstd 1.5.5，通过 `PIG_ZSTD` 指向可执行文件。
- SDK gzip bundle：在 `extensions/sdk` 目录运行 `go generate`。
- 模型目录没有内置数据，不需要生成器。

## 验证

```powershell
go test -mod=readonly ./...
go build -mod=readonly ./...
```
