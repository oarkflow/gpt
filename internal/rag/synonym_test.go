package rag

import "testing"

func TestSynonymGraphExpandsQueryAndRemovesStopwords(t *testing.T) {
	graph := NewSynonymGraph(map[string][]string{
		"prime minister": {"head of government", "premier", "pm"},
	}, []string{"who", "is", "the", "of"})
	expanded := graph.ExpandQuery("Who is the PM of Nepal?")
	want := []string{"pm", "nepal", "prime minister", "head of government", "premier"}
	for _, term := range want {
		if !contains(expanded, term) {
			t.Fatalf("expected %q in %#v", term, expanded)
		}
	}
}

func contains(values []string, value string) bool {
	for _, candidate := range values {
		if candidate == value {
			return true
		}
	}
	return false
}
