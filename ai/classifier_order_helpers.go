package ai

// inJSOrder applies the key order of the JavaScript object the questions form: array-index IDs first, ascending.
func (q ClassifierQuestions) inJSOrder() ClassifierQuestions {
	keys := make([]string, len(q))
	for i, entry := range q {
		keys[i] = entry.ID
	}
	ordered := make(ClassifierQuestions, len(q))
	for i, index := range jsObjectKeyOrder(keys) {
		ordered[i] = q[index]
	}
	return ordered
}

func orderedChoiceCriteria(criteria []ClassifierChoiceCriterion) []ClassifierChoiceCriterion {
	keys := make([]string, len(criteria))
	for i, criterion := range criteria {
		keys[i] = criterion.Key
	}
	ordered := make([]ClassifierChoiceCriterion, len(criteria))
	for i, index := range jsObjectKeyOrder(keys) {
		ordered[i] = criteria[index]
	}
	return ordered
}
