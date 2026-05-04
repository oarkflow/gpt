package model

import (
	"context"
	"encoding/json"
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

func TestExtractiveProviderFormatsAnswerAsBulletsTableJSONAndCSV(t *testing.T) {
	provider := NewExtractiveProvider("extractive")
	base := CompletionRequest{
		Query: "storage capacity owner status",
		Messages: []domain.Message{
			{Role: "system", Content: "Context:\n[source-b] Capacity report\nStorage capacity: 12 TB. Owner: Platform Team. Status: production."},
			{Role: "user", Content: "storage capacity owner status"},
		},
	}
	tests := []struct {
		name   string
		format string
		check  func(*testing.T, string)
	}{
		{name: "bullets", format: FormatBullets, check: func(t *testing.T, got string) {
			if !strings.HasPrefix(got, "- ") || !strings.Contains(got, "\n- Owner: Platform Team.") {
				t.Fatalf("expected bullet list, got %q", got)
			}
		}},
		{name: "table", format: FormatTable, check: func(t *testing.T, got string) {
			if !strings.HasPrefix(got, "| Item | Detail |") || !strings.Contains(got, "| 1 | Storage capacity: 12 TB.") {
				t.Fatalf("expected markdown table, got %q", got)
			}
		}},
		{name: "json", format: FormatJSON, check: func(t *testing.T, got string) {
			var payload map[string]any
			if err := json.Unmarshal([]byte(got), &payload); err != nil {
				t.Fatalf("expected valid json, got %q: %v", got, err)
			}
			if !strings.Contains(payload["answer"].(string), "Storage capacity: 12 TB") {
				t.Fatalf("expected grounded answer in json, got %#v", payload)
			}
		}},
		{name: "csv", format: FormatCSV, check: func(t *testing.T, got string) {
			if !strings.HasPrefix(got, "item,detail\n") || !strings.Contains(got, "1,Storage capacity: 12 TB.") {
				t.Fatalf("expected csv, got %q", got)
			}
		}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			req := base
			req.Format = ResponseFormat{Format: tc.format}
			resp, err := provider.Complete(context.Background(), req)
			if err != nil {
				t.Fatal(err)
			}
			tc.check(t, resp.Content)
		})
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
	if !strings.Contains(resp.Content, "The platform is divided into seven regions for deployment.") {
		t.Fatalf("expected evidence to contain relevant sentence, got %q", resp.Content)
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

func TestExtractiveProviderDescriptiveQuestionSkipsInfoboxResidue(t *testing.T) {
	provider := NewExtractiveProvider("extractive")
	resp, err := provider.Complete(context.Background(), CompletionRequest{
		Query: "describe flag nepal",
		Messages: []domain.Message{
			{Role: "system", Content: "### CONTEXT BLOCKS\n[wiki] https://en.wikipedia.org/wiki/Nepal / Flag\nSection: Flag\nURL: https://en.wikipedia.org/wiki/Nepal\nScore: 39.0000\nEmblem Motto: Janani Janmabhumishcha Swargadapi Gariyasi Mother and Motherland are Greater Than Heaven. Anthem: Sayaun Thunga Phulka Hundreds of Flowers. The national flag of Nepal is the world's only non-quadrilateral national flag. It is a simplified combination of two single pennons.\n\n### USER QUESTION\nDescribe flag of Nepal\n\n### ANSWER\n"},
			{Role: "user", Content: "Describe flag of Nepal"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(resp.Content, "world's only non-quadrilateral national flag") {
		t.Fatalf("expected real flag description, got %q", resp.Content)
	}
	for _, disallowed := range []string{"Motto", "Anthem", "Emblem"} {
		if strings.Contains(resp.Content, disallowed) {
			t.Fatalf("expected infobox residue to be skipped, got %q", resp.Content)
		}
	}
}

func TestExtractiveProviderDescriptiveQuestionReturnsNotFoundForSectionOnlyMatch(t *testing.T) {
	provider := NewExtractiveProvider("extractive")
	resp, err := provider.Complete(context.Background(), CompletionRequest{
		Query: "describe flag nepal",
		Messages: []domain.Message{
			{Role: "system", Content: "### CONTEXT BLOCKS\n[wiki] https://en.wikipedia.org/wiki/Nepal / Flag\nSection: Flag\nURL: https://en.wikipedia.org/wiki/Nepal\nScore: 39.0000\nEmblem Motto: Janani Janmabhumishcha Swargadapi Gariyasi Mother and Motherland are Greater Than Heaven. Anthem: Sayaun Thunga Phulka Hundreds of Flowers.\n\n### USER QUESTION\nDescribe flag of Nepal\n\n### ANSWER\n"},
			{Role: "user", Content: "Describe flag of Nepal"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Content != "This information was not found in the ingested data." {
		t.Fatalf("expected not found for section-only flag evidence, got %q", resp.Content)
	}
}

func TestExtractiveProviderDescriptiveQuestionRejectsDifferentObject(t *testing.T) {
	provider := NewExtractiveProvider("extractive")
	resp, err := provider.Complete(context.Background(), CompletionRequest{
		Query: "describe flag nepal",
		Messages: []domain.Message{
			{Role: "system", Content: "### CONTEXT BLOCKS\n[wiki] https://en.wikipedia.org/wiki/Nepal / Sport Volleyball\nSection: Sport Volleyball\nURL: https://en.wikipedia.org/wiki/Nepal\nScore: 20.0000\nThe emblem of Nepal depicts the snowy Himalayas with the national flag at the crest.\n\n### USER QUESTION\nDescribe flag of Nepal\n\n### ANSWER\n"},
			{Role: "user", Content: "Describe flag of Nepal"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Content != "This information was not found in the ingested data." {
		t.Fatalf("expected not found for emblem description, got %q", resp.Content)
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
	if !strings.Contains(resp.Content, "Owner: Platform Team.") {
		t.Fatalf("expected owner evidence, got %q", resp.Content)
	}
}

func TestExtractiveProviderReturnsNotFoundWithoutEvidenceOverlap(t *testing.T) {
	provider := NewExtractiveProvider("extractive")
	resp, err := provider.Complete(context.Background(), CompletionRequest{
		Messages: []domain.Message{
			{Role: "system", Content: "### CONTEXT BLOCKS\n[source] Product\nOwner: Platform Team. Status: production.\n\n### USER QUESTION\nWhat is the database password?\n\n### ANSWER\n"},
			{Role: "user", Content: "What is the database password?"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Content != "This information was not found in the ingested data." {
		t.Fatalf("expected not found, got %q", resp.Content)
	}
}

func TestExtractiveProviderRequiresMeaningfulOverlapForMultiTermQuery(t *testing.T) {
	provider := NewExtractiveProvider("extractive")
	resp, err := provider.Complete(context.Background(), CompletionRequest{
		Query: "countries country that borders border with nepal",
		Messages: []domain.Message{
			{Role: "system", Content: "### CONTEXT BLOCKS\n[wiki] Nepal / Sport\nSection: Sport\nURL: memory://nepal\nScore: 50.0000\nThe emblem of Nepal depicts the snowy Himalayas and a plain white map of Nepal.\n\n### USER QUESTION\nCountries that borders with Nepal\n\n### ANSWER\n"},
			{Role: "user", Content: "Countries that borders with Nepal"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Content != "This information was not found in the ingested data." {
		t.Fatalf("expected not found for Nepal-only overlap, got %q", resp.Content)
	}
}

func TestExtractiveProviderDoesNotAnswerSpecificQuestionFromEntityOnlyOverlap(t *testing.T) {
	provider := NewExtractiveProvider("extractive")
	resp, err := provider.Complete(context.Background(), CompletionRequest{
		Query: "Favourite food in Nepal?",
		Messages: []domain.Message{
			{Role: "system", Content: "### CONTEXT BLOCKS\n[wiki] Nepal / Ancient Nepal\nSection: Ancient Nepal\nURL: memory://nepal\nScore: 15.0000\nThe oldest discovered archaeological evidence of human settlements in Nepal dates to around the same time.\n\n### USER QUESTION\nFavourite food in Nepal?\n\n### ANSWER\n"},
			{Role: "user", Content: "Favourite food in Nepal?"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Content != "This information was not found in the ingested data." {
		t.Fatalf("expected not found for entity-only overlap, got %q", resp.Content)
	}
}

func TestExtractiveProviderParsesGroundedPromptContextOnly(t *testing.T) {
	provider := NewExtractiveProvider("extractive")
	resp, err := provider.Complete(context.Background(), CompletionRequest{
		Query: "capital nepal",
		Messages: []domain.Message{
			{Role: "system", Content: "You are grounded.\n\n### CONTEXT BLOCKS\n[wiki] Nepal / Capital\nSection: Capital\nURL: memory://nepal\nIngestedAt: 2026-05-03T00:00:00Z\nScore: 9.2000\nKathmandu is the capital of Nepal.\n\n### USER QUESTION\nCapital of Nepal\n\n### ANSWER\nDo not copy this instruction."},
			{Role: "user", Content: "Capital of Nepal"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Content != "Capital Kathmandu is the capital of Nepal." {
		t.Fatalf("expected grounded context span, got %q", resp.Content)
	}
	if strings.Contains(resp.Content, "Do not copy") {
		t.Fatalf("expected answer delimiter to be ignored, got %q", resp.Content)
	}
}

func TestExtractiveProviderAnswersSupportedNeighborYesNoQuestion(t *testing.T) {
	provider := NewExtractiveProvider("extractive")
	resp, err := provider.Complete(context.Background(), CompletionRequest{
		Query:       "india neighbor county country nepal neighbour border",
		AnswerQuery: "india neighbor nepal neighbour border",
		Messages: []domain.Message{
			{Role: "system", Content: "### CONTEXT BLOCKS\n[wiki] Nepal / Foreign relations\nSection: Foreign relations\nURL: memory://nepal\nScore: 16.0000\nNepal pursues a policy of balanced relations with the two giant immediate neighbours, India and China; the 1950 Treaty of Peace and Friendship with India provides for a much closer relationship. Nepal and India share an open border with free movement of people.\n\n### USER QUESTION\nIs India a neighbor county of Nepal?\n\n### ANSWER\n"},
			{Role: "user", Content: "Is India a neighbor county of Nepal?"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(resp.Content, "Yes. ") {
		t.Fatalf("expected direct yes answer, got %q", resp.Content)
	}
	if !strings.Contains(resp.Content, "Nepal and India share an open border") {
		t.Fatalf("expected grounded evidence in answer, got %q", resp.Content)
	}
}

func TestExtractiveProviderDoesNotNegateYesNoFromUnrelatedWithout(t *testing.T) {
	provider := NewExtractiveProvider("extractive")
	resp, err := provider.Complete(context.Background(), CompletionRequest{
		Query:       "india neighbor county country nepal neighbour border",
		AnswerQuery: "india neighbor nepal neighbour border",
		Messages: []domain.Message{
			{Role: "system", Content: "### CONTEXT BLOCKS\n[wiki] Nepal / China relations\nSection: China relations\nURL: memory://nepal\nScore: 30.0000\nCitizens of both countries can cross the border and travel as far as 30 km without a visa. China is viewed favourably in Nepal owing to the absence of any border disputes or serious interference in internal politics, coupled with aid during emergencies; favourability increased after China helped Nepal during the blockade imposed by India.\n\n[wiki] Nepal / India relations\nSection: India relations\nURL: memory://nepal\nScore: 12.0000\nNepal and India share an open border with free movement of people, religious, cultural and marital ties.\n\n### USER QUESTION\nIs India a neighbor county of Nepal?\n\n### ANSWER\n"},
			{Role: "user", Content: "Is India a neighbor county of Nepal?"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if strings.HasPrefix(resp.Content, "No. ") {
		t.Fatalf("expected no unrelated negation, got %q", resp.Content)
	}
	if !strings.HasPrefix(resp.Content, "Yes. ") || !strings.Contains(resp.Content, "Nepal and India share an open border") {
		t.Fatalf("expected direct nearby evidence, got %q", resp.Content)
	}
}

func TestExtractiveProviderDoesNotTreatEmbeddedProperNameAsEntityAnswer(t *testing.T) {
	provider := NewExtractiveProvider("extractive")
	resp, err := provider.Complete(context.Background(), CompletionRequest{
		Query:       "india neighbor county country nepal neighbour border",
		AnswerQuery: "india neighbor nepal neighbour border",
		Messages: []domain.Message{
			{Role: "system", Content: "### CONTEXT BLOCKS\n[wiki] Nepal / History\nSection: History\nURL: memory://nepal\nScore: 30.0000\nThe rivalry between the Kingdom of Nepal and the East India Company over the control of states bordering Nepal eventually led to war.\n\n[wiki] Nepal / India relations\nSection: India relations\nURL: memory://nepal\nScore: 12.0000\nNepal and India share an open border with free movement of people.\n\n### USER QUESTION\nIs India a neighbor county of Nepal?\n\n### ANSWER\n"},
			{Role: "user", Content: "Is India a neighbor county of Nepal?"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(resp.Content, "Yes. ") || strings.Contains(resp.Content, "East India Company") {
		t.Fatalf("expected country entity evidence, got %q", resp.Content)
	}
}

func TestExtractiveProviderDoesNotAnswerYesNoWithoutRelationEvidence(t *testing.T) {
	provider := NewExtractiveProvider("extractive")
	resp, err := provider.Complete(context.Background(), CompletionRequest{
		Query: "india neighbor nepal",
		Messages: []domain.Message{
			{Role: "system", Content: "### CONTEXT BLOCKS\n[wiki] Nepal / Demographics\nSection: Demographics\nURL: memory://nepal\nScore: 16.0000\nNepal and India have religious, cultural and marital ties.\n\n### USER QUESTION\nIs India a neighbor of Nepal?\n\n### ANSWER\n"},
			{Role: "user", Content: "Is India a neighbor of Nepal?"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if strings.HasPrefix(resp.Content, "Yes. ") || strings.HasPrefix(resp.Content, "No. ") {
		t.Fatalf("expected no yes/no synthesis without relation evidence, got %q", resp.Content)
	}
}

func TestExtractiveProviderDoesNotUseRetrievalOnlyAliasAsProof(t *testing.T) {
	provider := NewExtractiveProvider("extractive")
	resp, err := provider.Complete(context.Background(), CompletionRequest{
		Query:       "india neighbor neighbour adjacent border bordering neighb county country nepal",
		AnswerQuery: "india neighbor nepal neighbour border",
		Messages: []domain.Message{
			{Role: "system", Content: "### CONTEXT BLOCKS\n[wiki] Nepal / Regional cooperation\nSection: Regional cooperation\nURL: memory://nepal\nScore: 30.0000\nNepal emphasises greater cooperation in South Asia and actively pushed for the establishment of SAARC. Nepal was one of the first countries to recognise an independent Bangladesh, and seaports in Bangladesh are seen as viable alternatives to India's monopoly on Nepal's third-country trade.\n\n### USER QUESTION\nIs India a neighbor county of Nepal?\n\n### ANSWER\n"},
			{Role: "user", Content: "Is India a neighbor county of Nepal?"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if strings.HasPrefix(resp.Content, "Yes. ") || strings.HasPrefix(resp.Content, "No. ") {
		t.Fatalf("expected retrieval-only country alias not to prove answer, got %q", resp.Content)
	}
}
