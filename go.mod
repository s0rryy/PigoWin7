module github.com/MichaelKinsy/PiG

go 1.20

// v0.5.0 cannot be installed with go install: its module source is larger than the Go module size limit. Use v0.5.1 or later.
retract v0.5.0

require (
	github.com/BurntSushi/toml v1.6.0
	github.com/MichaelKinsy/PiG/extensions/sdk v0.9.0
	github.com/Microsoft/go-winio v0.6.4
	github.com/charmbracelet/x/ansi v0.8.0
	github.com/clipperhouse/uax29/v2 v2.7.0
	github.com/dlclark/regexp2 v1.12.0
	github.com/fsnotify/fsnotify v1.5.4
	github.com/gofrs/flock v0.8.1
	github.com/google/uuid v1.6.0
	github.com/gorilla/websocket v1.5.4-0.20240701034025-d67f41855da4
	github.com/klauspost/compress v1.17.9
	github.com/lucasb-eyer/go-colorful v1.4.0 // indirect
	github.com/mattn/go-runewidth v0.0.23
	github.com/rivo/uniseg v0.4.7 // indirect
	github.com/tetratelabs/wazero v1.7.3
	go.yaml.in/yaml/v3 v3.0.5
	golang.org/x/mod v0.20.0
	golang.org/x/net v0.35.0
	golang.org/x/sys v0.49.0
	golang.org/x/term v0.29.0
	golang.org/x/text v0.22.0
)

replace (
	github.com/MichaelKinsy/PiG/extensions/sdk => ./extensions/sdk
	github.com/Microsoft/go-winio => ./third_party/vendor/go-winio
	golang.org/x/sys => ./third_party/vendor/x-sys
)
