package ai

// This build embeds no catalog records. A record is JSON supplied by a models
// store or an extension; there is no built-in row reference to resolve.

// isCatalogRecordRef reports whether s is a built-in row's own reference. No
// built-in row exists in this build.
func isCatalogRecordRef(s string) bool { return false }

// deriveCatalogRecord returns record with its top-level id and name replaced,
// keeping every other byte and the member order.
func deriveCatalogRecord(record, id, name string) string {
	return rewriteRecordIdentity(record, id, name)
}

// ResolveCatalogRecord returns the JSON a record stands for. With no embedded
// records, the record is already JSON.
func ResolveCatalogRecord(record string) string { return record }
