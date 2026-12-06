package coding

// Ports packages/coding-agent/src/core/client-identity.ts.

import (
	"github.com/MichaelKinsy/PiG/ai"
	compat "github.com/MichaelKinsy/PiG/internal/compat"
)

// getClientIdentity is how PiG's requests identify it to providers: a detailed `User-Agent` with PiG's version, and attribution to PiG as a CLI agent.
func getClientIdentity() *ai.ClientIdentity {
	return &ai.ClientIdentity{
		UserAgent:   compat.Ptr(ai.UserAgentDetailed),
		Version:     compat.Ptr(Version),
		Attribution: compat.Ptr(ai.PiAttribution),
	}
}
