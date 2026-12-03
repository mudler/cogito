package clients

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/mudler/cogito"
	"github.com/sashabaranov/go-openai"
)

// sentReasoning returns reasoning_content of each message in a request body.
func sentReasoning(t *testing.T, body string) []string {
	t.Helper()
	var req struct {
		Messages []struct {
			ReasoningContent string `json:"reasoning_content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal([]byte(body), &req); err != nil {
		t.Fatalf("request body: %v\n%s", err, body)
	}
	got := []string{}
	for _, m := range req.Messages {
		got = append(got, m.ReasoningContent)
	}
	return got
}

func TestClientsSendReasoningContent(t *testing.T) {
	history := []openai.ChatCompletionMessage{
		{Role: "user", Content: "q"},
		{Role: "assistant", Content: "a", ReasoningContent: "why"},
		{Role: "user", Content: "again"},
	}
	var body string
	srv := captureBody(t, func(b string) { body = b })
	defer srv.Close()

	for name, llm := range map[string]cogito.StreamingLLM{
		"openai":  NewOpenAILLM("m", "", srv.URL),
		"localai": NewLocalAILLM("m", "", srv.URL),
	} {
		calls := map[string]func() error{
			"completion": func() error {
				_, _, err := llm.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{Messages: history})
				return err
			},
			"stream": func() error {
				ch, err := llm.CreateChatCompletionStream(context.Background(), openai.ChatCompletionRequest{Messages: history})
				if err == nil {
					for range ch {
					}
				}
				return err
			},
			"ask": func() error {
				_, err := llm.Ask(context.Background(), cogito.NewFragment(history...))
				return err
			},
		}
		for method, call := range calls {
			t.Run(name+" "+method, func(t *testing.T) {
				body = ""
				if err := call(); err != nil {
					t.Fatal(err)
				}
				if got := sentReasoning(t, body); len(got) != 3 || got[1] != "why" {
					t.Fatalf("reasoning_content sent = %q", got)
				}
			})
		}
	}
}

// Native audio and video parts rebuild the last message.
func TestLocalAINativeLastMessageKeepsReasoning(t *testing.T) {
	var body string
	srv := captureBody(t, func(b string) { body = b })
	defer srv.Close()

	llm := NewLocalAILLM("m", "", srv.URL)
	llm.SetPendingNativeParts([]cogito.NativePart{{Kind: cogito.MediaAudio, Data: "AUDIO64", Format: "wav"}})
	_, _, err := llm.CreateChatCompletion(context.Background(), openai.ChatCompletionRequest{
		Messages: []openai.ChatCompletionMessage{{Role: "assistant", Content: "a", ReasoningContent: "why"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if got := sentReasoning(t, body); len(got) != 1 || got[0] != "why" {
		t.Fatalf("reasoning_content sent = %q", got)
	}
}
