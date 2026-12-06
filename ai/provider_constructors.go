package ai

// BuiltinProvider is the built-in "all" provider.
func BuiltinProvider() *ModelsProvider { return builtinProvider("all") }

// AnthropicProvider is the built-in "anthropic" provider.
func AnthropicProvider() *ModelsProvider { return builtinProvider("anthropic") }

// OpenaiProvider is the built-in "openai" provider.
func OpenaiProvider() *ModelsProvider { return builtinProvider("openai") }
