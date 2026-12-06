package compat

// Pinner is runtime.Pinner from Go 1.21. Go 1.20's collector does not move
// heap objects, so keeping the pinned values reachable is enough to keep them
// alive for the duration of the pin.
type Pinner struct {
	pinned []any
}

// Pin keeps ptr reachable until Unpin.
func (p *Pinner) Pin(ptr any) {
	p.pinned = append(p.pinned, ptr)
}

// Unpin releases every object pinned since the last Unpin.
func (p *Pinner) Unpin() {
	p.pinned = nil
}
