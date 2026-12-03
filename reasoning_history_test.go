package cogito

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/sashabaranov/go-openai"
)

// scriptedStreamingLLM replays one stream per request and keeps the requests.
type scriptedStreamingLLM struct {
	mockStreamingLLM
	streams  [][]StreamEvent
	requests []openai.ChatCompletionRequest
}

func (s *scriptedStreamingLLM) CreateChatCompletionStream(ctx context.Context, req openai.ChatCompletionRequest) (<-chan StreamEvent, error) {
	s.requests = append(s.requests, req)
	s.events, s.streams = s.streams[0], s.streams[1:]
	return s.mockStreamingLLM.CreateChatCompletionStream(ctx, req)
}

func TestStreamingDecisionKeepsReasoning(t *testing.T) {
	cases := map[string][]StreamEvent{
		"tool call": {
			{Type: StreamEventReasoning, Content: "I need "},
			{Type: StreamEventReasoning, Content: "to search."},
			{Type: StreamEventToolCall, ToolCallID: "c1", ToolName: "search", ToolArgs: `{}`},
			{Type: StreamEventDone, FinishReason: "tool_calls"},
		},
		"text only": {
			{Type: StreamEventReasoning, Content: "I need "},
			{Type: StreamEventReasoning, Content: "to search."},
			{Type: StreamEventContent, Content: "No need."},
			{Type: StreamEventDone, FinishReason: "stop"},
		},
	}
	for name, events := range cases {
		t.Run(name, func(t *testing.T) {
			result, err := decisionWithStreaming(context.Background(), &mockStreamingLLM{events: events},
				[]openai.ChatCompletionMessage{{Role: "user", Content: "q"}}, nil, "", 1, func(StreamEvent) {})
			if err != nil {
				t.Fatal(err)
			}
			if got := result.assistant.Portable.ReasoningContent; got != "I need to search." {
				t.Fatalf("reasoning in history = %q", got)
			}
		})
	}
}

func TestStreamingDecisionCorrectionKeepsReasoning(t *testing.T) {
	llm := &scriptedStreamingLLM{streams: [][]StreamEvent{
		{
			{Type: StreamEventReasoning, Content: "first try"},
			{Type: StreamEventToolCall, ToolCallID: "c1", ToolName: "search", ToolArgs: `{"q":`},
			{Type: StreamEventDone, FinishReason: "tool_calls"},
		},
		{{Type: StreamEventContent, Content: "ok"}, {Type: StreamEventDone, FinishReason: "stop"}},
	}}
	_, err := decisionWithStreaming(context.Background(), llm,
		[]openai.ChatCompletionMessage{{Role: "user", Content: "q"}}, nil, "", 2, func(StreamEvent) {})
	if err != nil {
		t.Fatal(err)
	}
	if got := llm.requests[1].Messages[1].ReasoningContent; got != "first try" {
		t.Fatalf("reasoning in correction request = %q", got)
	}
}

func TestExecuteToolsStreamingSendsReasoningBack(t *testing.T) {
	llm := &scriptedStreamingLLM{streams: [][]StreamEvent{
		{
			{Type: StreamEventReasoning, Content: "use the tool"},
			{Type: StreamEventToolCall, ToolCallID: "c1", ToolName: "reasoning", ToolArgs: `{"reasoning":"x"}`},
			{Type: StreamEventDone, FinishReason: "tool_calls"},
		},
		{
			{Type: StreamEventReasoning, Content: "answer now"},
			{Type: StreamEventContent, Content: "done"},
			{Type: StreamEventDone, FinishReason: "stop"},
		},
	}}
	f, err := ExecuteTools(llm, NewEmptyFragment().AddMessage(UserMessageRole, "q"),
		WithTools(reasoningTool()), WithIterations(3), WithStreamCallback(func(StreamEvent) {}))
	if err != nil {
		t.Fatal(err)
	}
	if len(llm.requests) != 2 {
		t.Fatalf("requests = %d", len(llm.requests))
	}
	var sent string
	for _, m := range llm.requests[1].Messages {
		if m.Role == "assistant" {
			sent = m.ReasoningContent
		}
	}
	if sent != "use the tool" {
		t.Fatalf("reasoning in next request = %q", sent)
	}
	if got := f.LastMessage().ReasoningContent; got != "answer now" {
		t.Fatalf("reasoning of the final reply = %q", got)
	}

	// A host that persists the history keeps the reasoning.
	conversation, err := f.Conversation()
	if err != nil {
		t.Fatal(err)
	}
	raw, err := json.Marshal(conversation)
	if err != nil {
		t.Fatal(err)
	}
	var reloaded []Message
	if err := json.Unmarshal(raw, &reloaded); err != nil {
		t.Fatal(err)
	}
	if got := reloaded[len(reloaded)-1].Portable.ReasoningContent; got != "answer now" {
		t.Fatalf("reasoning after reload = %q", got)
	}
}

func TestMergeConsecutiveAssistantMessagesKeepsReasoning(t *testing.T) {
	cases := []struct{ first, second, want string }{
		{"a", "b", "a\n\nb"},
		{"", "b", "b"},
		{"a", "", "a"},
	}
	for _, c := range cases {
		got := mergeConsecutiveAssistantMessages([]openai.ChatCompletionMessage{
			{Role: "assistant", Content: "x", ReasoningContent: c.first},
			{Role: "assistant", Content: "y", ReasoningContent: c.second},
		})
		if len(got) != 1 || got[0].ReasoningContent != c.want {
			t.Fatalf("merge(%q, %q) = %#v", c.first, c.second, got)
		}
	}
}
