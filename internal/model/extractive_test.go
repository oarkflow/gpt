package model

import (
	"context"
	"strings"
	"testing"

	"github.com/oarkflow/gpt/internal/domain"
)

func TestExtractiveProviderReturnsMostRelevantEvidenceBlock(t *testing.T) {
	provider := NewExtractiveProvider("extractive")
	resp, err := provider.Complete(context.Background(), CompletionRequest{
		Messages: []domain.Message{
			{Role: "system", Content: "Context:\n[source-a] Release notes\nThis block describes deployment status and rollout dates.\n\n[source-b] Capacity report\nStorage capacity: 12 TB. Owner: Platform Team."},
			{Role: "user", Content: "storage capacity"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(resp.Content, "Storage capacity: 12 TB") {
		t.Fatalf("expected relevant evidence block, got %q", resp.Content)
	}
	if strings.Contains(resp.Content, "deployment status") {
		t.Fatalf("expected only the selected evidence block, got %q", resp.Content)
	}
}

func TestExtractiveProviderUsesGenericTokenVariants(t *testing.T) {
	provider := NewExtractiveProvider("extractive")
	resp, err := provider.Complete(context.Background(), CompletionRequest{
		Messages: []domain.Message{
			{Role: "system", Content: "Context:\n[source-a] Travel\nInternational visitors prefer mountain routes and heritage destinations."},
			{Role: "user", Content: "places to visit"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(resp.Content, "visitors") {
		t.Fatalf("expected variant match evidence, got %q", resp.Content)
	}
}

func TestExtractiveProviderUsesRetrievalQueryForEvidenceSelection(t *testing.T) {
	provider := NewExtractiveProvider("extractive")
	resp, err := provider.Complete(context.Background(), CompletionRequest{
		Query: "Best places to visit in Nepal destinations tourism",
		Messages: []domain.Message{
			{Role: "system", Content: "Context:\n[source-a] Tourism\nTourism is a major industry. Visitor spending is lower than average. Premier destinations include Pokhara, the Annapurna trekking circuit, Lumbini, Sagarmatha National Park, Kathmandu Valley, and Chitwan National Park."},
			{Role: "user", Content: "Best places to visit in Nepal?"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(resp.Content, "Premier destinations include Pokhara") {
		t.Fatalf("expected destination evidence span, got %q", resp.Content)
	}
}

func TestExtractiveProviderReturnsMostRelevantSpan(t *testing.T) {
	provider := NewExtractiveProvider("extractive")
	resp, err := provider.Complete(context.Background(), CompletionRequest{
		Messages: []domain.Message{
			{Role: "system", Content: "Context:\n[source] Architecture\nThis paragraph describes unrelated release notes. The platform is divided into seven regions for deployment. Another sentence discusses ownership."},
			{Role: "user", Content: "how many regions in platform"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Content != "The platform is divided into seven regions for deployment." {
		t.Fatalf("unexpected evidence span %q", resp.Content)
	}
}

func TestExtractiveProviderIgnoresContextHeaderURLForSpanSelection(t *testing.T) {
	provider := NewExtractiveProvider("extractive")
	resp, err := provider.Complete(context.Background(), CompletionRequest{
		Messages: []domain.Message{
			{Role: "system", Content: "Context:\n[source] http://example.com/item\nThe service is divided into seven zones for routing."},
			{Role: "user", Content: "how many zones"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Content != "The service is divided into seven zones for routing." {
		t.Fatalf("unexpected evidence span %q", resp.Content)
	}
}

func TestExtractiveProviderUsesSectionTitleAsEvidence(t *testing.T) {
	provider := NewExtractiveProvider("extractive")
	resp, err := provider.Complete(context.Background(), CompletionRequest{
		Messages: []domain.Message{
			{Role: "system", Content: "Context:\n[source] http://example.test/profile / Capital\nand largest city Kathmandu"},
			{Role: "user", Content: "capital"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Content != "Capital and largest city Kathmandu" {
		t.Fatalf("unexpected evidence span %q", resp.Content)
	}
}

func TestExtractiveProviderRanksSectionTitleOverBodyEntity(t *testing.T) {
	provider := NewExtractiveProvider("extractive")
	resp, err := provider.Complete(context.Background(), CompletionRequest{
		Messages: []domain.Message{
			{Role: "system", Content: "Retrieved context:\n\n[source] http://example.test/profile / Biodiversity\nThe earliest inhabitants of modern Nepal and adjoining areas are believed to be people from somewhere.\n\n[source] http://example.test/profile / Area\nTotal 147,516 km2."},
			{Role: "user", Content: "What is the area of Nepal?"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Content != "Area Total 147,516 km2." {
		t.Fatalf("expected area evidence, got %q", resp.Content)
	}
}

func TestExtractiveProviderPrefersFieldBucketOverSubjectParagraph(t *testing.T) {
	provider := NewExtractiveProvider("extractive")
	resp, err := provider.Complete(context.Background(), CompletionRequest{
		Query: "area nepal",
		Messages: []domain.Message{
			{Role: "system", Content: "Retrieved context:\n\n[wikipedia-nepal] http://en.wikipedia.org/wiki/Nepal / Area\n• Total 147,516 km (56,956 sq mi) ( 93rd )\n\n[wikipedia-nepal] http://en.wikipedia.org/wiki/Nepal / Ancient Nepal\nThe earliest inhabitants of modern Nepal and adjoining areas are believed to be people from the Indus Valley Civilisation ."},
			{Role: "user", Content: "What is the area of Nepal?"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(resp.Content, "147,516") {
		t.Fatalf("expected area field bucket, got %q", resp.Content)
	}
}

func TestExtractiveProviderRemovesReferenceMarkerArtifacts(t *testing.T) {
	provider := NewExtractiveProvider("extractive")
	resp, err := provider.Complete(context.Background(), CompletionRequest{
		Messages: []domain.Message{
			{Role: "system", Content: "Context:\n[source] Report\n[ 5 ] [ 79 ] The platform is divided into seven zones for routing."},
			{Role: "user", Content: "how many zones"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Content != "The platform is divided into seven zones for routing." {
		t.Fatalf("unexpected evidence span %q", resp.Content)
	}
}

func TestExtractiveProviderDoesNotSynthesizeAnswer(t *testing.T) {
	provider := NewExtractiveProvider("extractive")
	resp, err := provider.Complete(context.Background(), CompletionRequest{
		Messages: []domain.Message{
			{Role: "system", Content: "Context:\n[source] Product\nOwner: Platform Team. Status: production."},
			{Role: "user", Content: "owner"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Content != "Owner: Platform Team." {
		t.Fatalf("unexpected synthesized output %q", resp.Content)
	}
}
