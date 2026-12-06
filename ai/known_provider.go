package ai

// KnownProvider is a built-in provider id. Ports packages/ai/src/types.ts (KnownProvider).
type KnownProvider string

const (
	KnownProviderAnthropic KnownProvider = "anthropic"
	KnownProviderOpenai    KnownProvider = "openai"
)

// ProviderID is a provider id: a KnownProvider or any other string (types.ts ProviderId = KnownProvider | string).
type ProviderID = string
