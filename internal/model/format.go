package model

import (
	"encoding/csv"
	"encoding/json"
	"strings"
)

const notFoundContent = "This information was not found in the ingested data."

func NormalizeResponseFormat(format ResponseFormat) ResponseFormat {
	format.Format = strings.ToLower(strings.TrimSpace(format.Format))
	format.Intent = strings.ToLower(strings.TrimSpace(format.Intent))
	switch format.Format {
	case "", FormatAuto:
		format.Format = FormatText
	case FormatText, FormatSummary, FormatBullets, FormatNumberedList, FormatTable, FormatJSON, FormatCSV:
	default:
		format.Format = FormatText
	}
	return format
}

func FormatAnswer(content string, format ResponseFormat) string {
	format = NormalizeResponseFormat(format)
	content = strings.TrimSpace(content)
	if content == "" || content == notFoundContent || format.Format == FormatText {
		return content
	}
	switch format.Format {
	case FormatSummary:
		return firstSentence(content)
	case FormatBullets:
		return formatBullets(content)
	case FormatNumberedList:
		return formatNumbered(content)
	case FormatTable:
		return formatMarkdownTable(content)
	case FormatJSON:
		return formatJSON(content)
	case FormatCSV:
		return formatCSV(content)
	default:
		return content
	}
}

func EnsureJSONContent(content string) string {
	trimmed := strings.TrimSpace(content)
	if json.Valid([]byte(trimmed)) {
		return trimmed
	}
	return formatJSON(trimmed)
}

func firstSentence(content string) string {
	parts := splitAnswerItems(content)
	if len(parts) == 0 {
		return content
	}
	return parts[0]
}

func formatBullets(content string) string {
	items := splitAnswerItems(content)
	if len(items) == 0 {
		return content
	}
	var b strings.Builder
	for i, item := range items {
		if i > 0 {
			b.WriteByte('\n')
		}
		b.WriteString("- ")
		b.WriteString(item)
	}
	return b.String()
}

func formatNumbered(content string) string {
	items := splitAnswerItems(content)
	if len(items) == 0 {
		return content
	}
	var b strings.Builder
	for i, item := range items {
		if i > 0 {
			b.WriteByte('\n')
		}
		b.WriteString(strconvItoa(i + 1))
		b.WriteString(". ")
		b.WriteString(item)
	}
	return b.String()
}

func formatMarkdownTable(content string) string {
	items := splitAnswerItems(content)
	if len(items) == 0 {
		return content
	}
	var b strings.Builder
	b.WriteString("| Item | Detail |\n| --- | --- |")
	for i, item := range items {
		b.WriteByte('\n')
		b.WriteString("| ")
		b.WriteString(strconvItoa(i + 1))
		b.WriteString(" | ")
		b.WriteString(escapeMarkdownTable(item))
		b.WriteString(" |")
	}
	return b.String()
}

func formatJSON(content string) string {
	items := splitAnswerItems(content)
	if len(items) == 0 {
		items = []string{content}
	}
	payload := map[string]any{
		"answer": content,
		"items":  items,
	}
	data, err := json.Marshal(payload)
	if err != nil {
		return `{"answer":""}`
	}
	return string(data)
}

func formatCSV(content string) string {
	items := splitAnswerItems(content)
	if len(items) == 0 {
		items = []string{content}
	}
	var b strings.Builder
	w := csv.NewWriter(&b)
	_ = w.Write([]string{"item", "detail"})
	for i, item := range items {
		_ = w.Write([]string{strconvItoa(i + 1), item})
	}
	w.Flush()
	return strings.TrimRight(b.String(), "\n")
}

func splitAnswerItems(content string) []string {
	content = strings.TrimSpace(content)
	if content == "" {
		return nil
	}
	lines := strings.Split(content, "\n")
	var items []string
	for _, line := range lines {
		line = strings.TrimSpace(line)
		line = strings.TrimPrefix(line, "- ")
		line = strings.TrimPrefix(line, "* ")
		line = trimNumberedPrefix(line)
		if line != "" {
			items = append(items, strings.TrimSpace(line))
		}
	}
	if len(items) > 1 {
		return items
	}
	items = nil
	for _, sentence := range strings.FieldsFunc(content, func(r rune) bool {
		return r == '.' || r == ';'
	}) {
		sentence = strings.TrimSpace(sentence)
		if sentence != "" {
			items = append(items, sentence+".")
		}
	}
	if len(items) == 0 {
		items = []string{content}
	}
	return items
}

func trimNumberedPrefix(line string) string {
	i := 0
	for i < len(line) && line[i] >= '0' && line[i] <= '9' {
		i++
	}
	if i > 0 && i+1 < len(line) && line[i] == '.' && line[i+1] == ' ' {
		return line[i+2:]
	}
	return line
}

func escapeMarkdownTable(input string) string {
	return strings.ReplaceAll(input, "|", "\\|")
}

func strconvItoa(n int) string {
	if n == 0 {
		return "0"
	}
	var buf [20]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	return string(buf[i:])
}
