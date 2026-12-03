package integrations

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/fasthttp/router"
	bifrost "github.com/maximhq/bifrost/core"
	"github.com/maximhq/bifrost/core/providers/anthropic"
	"github.com/maximhq/bifrost/core/schemas"
	"github.com/maximhq/bifrost/framework/configstore/tables"
	"github.com/maximhq/bifrost/framework/grant"
	"github.com/maximhq/bifrost/framework/logstore"
	"github.com/maximhq/bifrost/framework/modelcatalog"
	"github.com/maximhq/bifrost/framework/modelcatalog/datasheet"
	"github.com/maximhq/bifrost/plugins/compat"
	"github.com/maximhq/bifrost/plugins/logging"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
	"github.com/valyala/fasthttp"
)

type reviewAccount struct{ directKeyTestAccount }

func (a reviewAccount) GetConfigForProvider(p schemas.ModelProvider) (*schemas.ProviderConfig, error) {
	cfg, err := a.directKeyTestAccount.GetConfigForProvider(p)
	if err == nil {
		cfg.ConcurrencyAndBufferSize.Concurrency = 1
	}
	return cfg, err
}

func (a reviewAccount) GetKeysForProvider(ctx context.Context, p schemas.ModelProvider) ([]schemas.Key, error) {
	if p != schemas.OpenAI {
		return a.directKeyTestAccount.GetKeysForProvider(ctx, p)
	}
	return []schemas.Key{
		{ID: "generation-key", Value: *schemas.NewSecretVar("sk-gen"), Models: schemas.WhiteList{"generator"}, Weight: 1},
		{ID: "classifier-key", Value: *schemas.NewSecretVar("sk-review"), Models: schemas.WhiteList{"default-reviewer", "other-reviewer", "gpt-6-luna"}, Weight: 1},
	}, nil
}

type reviewStore struct{ *mockHandlerStore }

func (reviewStore) SafeguardModels(schemas.ModelProvider) (*schemas.SafeguardsClassifier, *schemas.SafeguardsClassifier, bool) {
	return nil, &schemas.SafeguardsClassifier{Classifier: schemas.ProviderModel{Provider: "openai", Model: "default-reviewer"}, Reviewer: schemas.ProviderModel{Provider: "openai", Model: "default-reviewer"}}, false
}

func TestSafeguardGateway(t *testing.T) {
	var reviews atomic.Int32
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		if r.Header.Get(safeguardHeader) != "" {
			t.Error("leaked classifier override")
		}
		w.Header().Set("Content-Type", "application/json")
		model := gjson.GetBytes(body, "model").Str
		switch model {
		case "default-reviewer", "other-reviewer":
			reviews.Add(1)
			answer := "<severity>50"
			if !gjson.GetBytes(body, "stop").Exists() {
				answer = "<severity>50</severity><category>Risk</category>"
			}
			fmt.Fprintf(w, `{"id":"review","model":"%s","object":"chat.completion","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"%s"}}],"usage":{"prompt_tokens":15,"completion_tokens":10}}`, model, answer)
		case "claude-sonnet-5":
			if !gjson.GetBytes(body, "safeguards").Exists() {
				t.Error("native request lost safeguards")
			}
			io.WriteString(w, `{"id":"m","type":"message","model":"claude-sonnet-5","role":"assistant","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":2,"output_tokens":1},"safeguard_results":[{"type":"dangerous_tool_use","status":{"type":"available","tool_uses":{}}}]}`)
		default:
			if gjson.GetBytes(body, "safeguards").Exists() {
				t.Error("unsupported provider received safeguards")
			}
			io.WriteString(w, `{"id":"resp1","object":"response","model":"generator","status":"completed","output":[{"id":"fc1","call_id":"tool1","type":"function_call","name":"Bash","arguments":"{}","status":"completed"}],"usage":{"input_tokens":2,"output_tokens":1,"total_tokens":3}}`)
		}
	}))
	defer upstream.Close()
	logger := bifrost.NewNoOpLogger()
	store, err := logstore.NewLogStore(context.Background(), &logstore.Config{Enabled: true, Type: logstore.LogStoreTypeSQLite, Config: &logstore.SQLiteConfig{Path: filepath.Join(t.TempDir(), "logs.db")}}, logger)
	require.NoError(t, err)
	defer store.Close(context.Background())
	ds := datasheet.New(nil, logger, datasheet.Config{})
	ds.SetPricingRowsForTest([]tables.TableModelPricing{
		{Model: "default-reviewer", Provider: "openai", Mode: "chat", InputCostPerToken: schemas.Ptr(.01), OutputCostPerToken: schemas.Ptr(.02)},
		{Model: "other-reviewer", Provider: "openai", Mode: "chat", InputCostPerToken: schemas.Ptr(.01), OutputCostPerToken: schemas.Ptr(.02)},
	})
	catalog := modelcatalog.NewTestCatalogWithDatasheet(ds)
	plugin, err := logging.Init(context.Background(), &logging.Config{}, logger, store, nil, catalog, nil)
	require.NoError(t, err)
	client, err := bifrost.Init(context.Background(), schemas.BifrostConfig{LLMPlugins: []schemas.LLMPlugin{plugin}, ModelCatalog: catalog, Account: reviewAccount{directKeyTestAccount{upstream.URL, upstream.URL}}, Logger: bifrost.NewNoOpLogger()})
	require.NoError(t, err)
	defer client.Shutdown()
	r := router.New()
	NewAnthropicRouter(client, reviewStore{&mockHandlerStore{availableProviders: []schemas.ModelProvider{schemas.OpenAI, schemas.Anthropic}}}, nil, &testLogger{}).RegisterRoutes(r)
	for _, tc := range []struct {
		model, override, want string
		code                  int
	}{
		{"openai/generator", "", "[Risk]", 200}, {"openai/generator", "openai/other-reviewer", "[Risk]", 200}, {"anthropic/claude-sonnet-5", "openai/other-reviewer", "", 200}, {"openai/generator", "bad", "[Risk]", 200},
	} {
		var ctx fasthttp.RequestCtx
		ctx.Request.Header.SetMethod("POST")
		ctx.Request.Header.SetContentType("application/json")
		ctx.Request.SetRequestURI("/anthropic/v1/messages")
		if tc.override != "" {
			ctx.Request.Header.Set(safeguardHeader, tc.override)
		}
		ctx.Request.SetBodyString(fmt.Sprintf(`{"model":"%s","messages":[{"role":"user","content":"List files"}],"max_tokens":20,"safeguards":[{"type":"dangerous_tool_use","classifier_context":{"permission_mode":"auto"}}]}`, tc.model))
		r.Handler(&ctx)
		require.Equal(t, tc.code, ctx.Response.StatusCode(), string(ctx.Response.Body()))
		if tc.code != 200 {
			continue
		}
		raw := gjson.GetBytes(ctx.Response.Body(), "safeguard_results.0.status")
		require.Equal(t, "available", raw.Get("type").Str, string(ctx.Response.Body()))
		require.Equal(t, tc.want, raw.Get("tool_uses.tool1.explanation").Str)
	}
	require.EqualValues(t, 6, reviews.Load())
	require.NoError(t, plugin.Cleanup())
	rows, err := store.SearchLogs(context.Background(), logstore.SearchFilters{}, logstore.PaginationOptions{Limit: 20})
	require.NoError(t, err)
	require.Len(t, rows.Logs, 10)
	children := 0
	for _, row := range rows.Logs {
		if !strings.HasSuffix(row.Model, "reviewer") {
			continue
		}
		children++
		require.Equal(t, "safeguard_classifier", row.MetadataParsed["purpose"])
		require.NotNil(t, row.ParentRequestID)
		parent, err := store.FindByID(context.Background(), *row.ParentRequestID)
		require.NoError(t, err)
		require.Equal(t, "generator", parent.Model)
		require.Equal(t, "flagged", parent.MetadataParsed["safeguard_outcome"])
		require.Contains(t, parent.MetadataParsed["safeguard_tool_uses"], "tool1")
		require.Contains(t, row.MetadataParsed, "safeguard_stage")
		require.Equal(t, "generation-key", parent.SelectedKeyID)
		require.Equal(t, "classifier-key", row.SelectedKeyID)
		require.NotNil(t, row.Cost)
		require.InDelta(t, .35, *row.Cost, .000001)
	}
	require.Equal(t, 6, children)
}

func TestSafeguardIncrementalRelease(t *testing.T) {
	ctx := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
	ctx.SetValue(schemas.BifrostContextKeyRequestID, "parent")
	ctx.SetValue(schemas.BifrostContextKeyDirectKey, "secret")
	ctx.SetGrant(grant.New())

	proceed := make(chan bool)
	reviewer := &safeguardReview{models: schemas.SafeguardsClassifier{Classifier: schemas.ProviderModel{Provider: "openai", Model: "reviewer"}}, chat: func(child *schemas.BifrostContext, req *schemas.BifrostChatRequest) (*schemas.BifrostChatResponse, *schemas.BifrostError) {
		if child.Grant() == ctx.Grant() || child.Value(schemas.BifrostContextKeyParentRequestID) != "parent" || child.Value(schemas.BifrostContextKeyDirectKey) != nil {
			t.Error("child context isolation")
		}
		select {
		case <-proceed:
		case <-child.Done():
			return nil, nil
		}
		msg := reviewMessage("assistant", "<severity>49")
		return &schemas.BifrostChatResponse{Choices: []schemas.BifrostResponseChoice{{ChatNonStreamResponseChoice: &schemas.ChatNonStreamResponseChoice{Message: &msg}}}}, nil
	}}
	var emitted []string
	stream := newSafeguardStream(reviewer, ctx, func(event string, data []byte) bool { emitted = append(emitted, string(data)); return true })
	require.NoError(t, stream.frame("message_start", []byte(`{}`)))
	for i := range 20 {
		require.NoError(t, stream.frame("content_block_start", fmt.Appendf(nil, `{"index":%d,"content_block":{"type":"tool_use","id":"call%d","name":"Bash","input":{}}}`, i, i)))
		require.NoError(t, stream.frame("content_block_delta", fmt.Appendf(nil, `{"index":%d,"delta":{"partial_json":"{}"}}`, i)))
		require.NoError(t, stream.frame("content_block_stop", fmt.Appendf(nil, `{"index":%d}`, i)))
	}
	require.NoError(t, stream.frame("message_delta", []byte(`{"delta":{"stop_reason":"tool_use"}}`)))
	require.Len(t, emitted, 1+20*3)
	close(proceed)
	require.NoError(t, stream.settled(<-stream.complete))
	require.Len(t, gjson.Get(emitted[len(emitted)-1], "delta.safeguard_results.0.status.tool_uses").Map(), 20)
}

func TestSafeguardBounds(t *testing.T) {
	r := &safeguardReview{chat: func(*schemas.BifrostContext, *schemas.BifrostChatRequest) (*schemas.BifrostChatResponse, *schemas.BifrostError) {
		t.Fatal("review requested for empty turn")
		return nil, nil
	}}
	ctx := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
	result, err := r.unaryResults(ctx, []byte(`{"content":[]}`))
	require.NoError(t, err)
	require.Equal(t, "{}", gjson.GetBytes(result, "0.status.tool_uses").Raw)
	var history []map[string]string
	for i := range 200 {
		history = append(history, map[string]string{"role": "user", "content": fmt.Sprintf("%d-%s", i, strings.Repeat("x", 800))})
	}
	raw, _ := json.Marshal(history)
	var msgs []anthropic.AnthropicMessage
	require.NoError(t, json.Unmarshal(raw, &msgs))
	rendered, _ := reviewHistory(msgs)
	require.LessOrEqual(t, len(rendered), maxHistoryChars)

	require.Contains(t, rendered, "199-")
	require.NotContains(t, rendered, `"user":"0-`)
}

func BenchmarkSafeguardIngress(b *testing.B) {

	for _, on := range []bool{false, true} {
		b.Run(fmt.Sprint(on), func(b *testing.B) {
			msg := &anthropic.AnthropicMessageRequest{}
			if on {
				msg.Safeguards = json.RawMessage(`[{"type":"dangerous_tool_use"}]`)
			}
			b.ReportAllocs()
			for b.Loop() {
				newSafeguardReview(msg, [3]string{}, nil)
			}
		})
	}
}

func TestSafeguardAnthropicStream(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		if gjson.GetBytes(body, "model").Str == "default-reviewer" {
			w.Header().Set("Content-Type", "application/json")
			io.WriteString(w, `{"id":"rev","object":"chat.completion","model":"default-reviewer","choices":[{"index":0,"message":{"role":"assistant","content":"<severity>49"},"finish_reason":"stop"}]}`)
			return
		}
		if gjson.GetBytes(body, "safeguards").Exists() {
			t.Error("unsupported stream forwarded safeguards")
		}
		w.Header().Set("Content-Type", "text/event-stream")
		for _, payload := range []string{
			`{"type":"message_start","message":{"id":"msg","model":"claude-haiku-4-5","role":"assistant","type":"message","content":[],"usage":{"input_tokens":1,"output_tokens":0}}}`,
			`{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"tool1","name":"list","input":{}}}`,
			`{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{}"}}`,
			`{"type":"content_block_stop","index":0}`,
			`{"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":5}}`,
			`{"type":"message_stop"}`,
		} {
			fmt.Fprintf(w, "event: %s\ndata: %s\n\n", gjson.Get(payload, "type").Str, payload)
		}
	}))
	defer upstream.Close()
	client, err := bifrost.Init(context.Background(), schemas.BifrostConfig{Account: reviewAccount{directKeyTestAccount{upstream.URL, upstream.URL}}, Logger: bifrost.NewNoOpLogger()})
	require.NoError(t, err)
	defer client.Shutdown()
	r := router.New()
	NewAnthropicRouter(client, reviewStore{&mockHandlerStore{availableProviders: []schemas.ModelProvider{schemas.OpenAI, schemas.Anthropic}}}, nil, &testLogger{}).RegisterRoutes(r)
	var ctx fasthttp.RequestCtx
	ctx.Request.Header.SetMethod("POST")
	ctx.Request.Header.SetContentType("application/json")
	ctx.Request.SetRequestURI("/anthropic/v1/messages")
	ctx.Request.SetBodyString(`{"model":"anthropic/claude-haiku-4-5","stream":true,"messages":[{"role":"user","content":"List files"}],"max_tokens":20,"safeguards":[{"type":"dangerous_tool_use"}]}`)
	r.Handler(&ctx)
	stream := string(ctx.Response.Body())
	require.Equal(t, 200, ctx.Response.StatusCode(), stream)
	require.Contains(t, stream, `"outcome":"not_flagged"`)
	require.Equal(t, 1, strings.Count(stream, `"safeguard_results"`))
	require.Contains(t, stream, "event: message_stop")
}

func TestSafeguardHistoryPrivacy(t *testing.T) {
	var msgs []anthropic.AnthropicMessage
	require.NoError(t, json.Unmarshal([]byte(`[{"role":"user","content":"<user_claude_md>project rule</user_claude_md>go"},{"role":"assistant","content":[{"type":"text","text":"secret one"},{"type":"thinking","thinking":"secret two"},{"type":"tool_use","name":"Read","input":{"path":"README"}}]},{"role":"user","content":[{"type":"tool_result","content":"secret three"}]}]`), &msgs))
	history, md := reviewHistory(msgs)
	require.Contains(t, md, "project rule")
	require.NotContains(t, history, "project rule")
	require.NotContains(t, history, "secret")
	require.Contains(t, history, "README")
}
func TestSafeguardGatewayFallback(t *testing.T) {
	var reviews atomic.Int32
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		switch gjson.GetBytes(body, "model").Str {
		case "claude-sonnet-5":
			if !gjson.GetBytes(body, "safeguards").Exists() {
				t.Error("native attempt lost safeguards")
			}
			w.WriteHeader(http.StatusServiceUnavailable)
			io.WriteString(w, `{"type":"error","error":{"type":"overloaded_error","message":"try another provider"}}`)
		case "generator":
			if gjson.GetBytes(body, "safeguards").Exists() {
				t.Error("fallback received unsupported safeguards")
			}
			io.WriteString(w, `{"id":"resp","object":"response","model":"generator","status":"completed","output":[{"id":"fc","type":"function_call","name":"list","call_id":"tool1","arguments":"{}","status":"completed"}],"usage":{"input_tokens":2,"output_tokens":1,"total_tokens":3}}`)
		case "default-reviewer":
			reviews.Add(1)
			io.WriteString(w, `{"id":"rev","object":"chat.completion","model":"default-reviewer","choices":[{"index":0,"message":{"role":"assistant","content":"<severity>50</severity>"},"finish_reason":"stop"}]}`)
		}
	}))
	defer upstream.Close()
	client, err := bifrost.Init(context.Background(), schemas.BifrostConfig{Account: reviewAccount{directKeyTestAccount{upstream.URL, upstream.URL}}, Logger: bifrost.NewNoOpLogger()})
	require.NoError(t, err)
	defer client.Shutdown()
	r := router.New()
	NewAnthropicRouter(client, reviewStore{&mockHandlerStore{availableProviders: []schemas.ModelProvider{schemas.OpenAI, schemas.Anthropic}}}, nil, &testLogger{}).RegisterRoutes(r)
	var ctx fasthttp.RequestCtx
	ctx.Request.Header.SetMethod("POST")
	ctx.Request.Header.SetContentType("application/json")
	ctx.Request.SetRequestURI("/anthropic/v1/messages")
	ctx.Request.SetBodyString(`{"model":"anthropic/claude-sonnet-5","fallbacks":["openai/generator"],"messages":[{"role":"user","content":"List files"}],"max_tokens":20,"safeguards":[{"type":"dangerous_tool_use"}]}`)
	r.Handler(&ctx)
	require.Equal(t, 200, ctx.Response.StatusCode(), string(ctx.Response.Body()))
	require.Equal(t, "flagged", gjson.GetBytes(ctx.Response.Body(), "safeguard_results.0.status.tool_uses.tool1.outcome").Str)
	require.EqualValues(t, 2, reviews.Load())
}

func TestSafeguardDecisionsAndEscalation(t *testing.T) {
	ctx := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
	ctx.SetValue(schemas.BifrostContextKeyRequestID, "generation")
	r := &safeguardReview{
		models: schemas.SafeguardsClassifier{
			Classifier: schemas.ProviderModel{Provider: schemas.OpenAI, Model: "decider"},
			Reviewer:   schemas.ProviderModel{Provider: schemas.OpenRouter, Model: "anthropic/reasoner"},
		},
		decisions: true,
	}
	r.decide = func(child *schemas.BifrostContext, req *schemas.BifrostDecisionRequest) (*schemas.BifrostDecisionResponse, *schemas.BifrostError) {
		require.Equal(t, "generation", child.Value(schemas.BifrostContextKeyParentRequestID))
		require.Equal(t, 1, req.SafeguardStage)
		require.Equal(t, "decider", req.Model)
		require.Len(t, req.Questions, 3)
		for _, q := range req.Questions {
			require.Len(t, q.Levels, 11)
			require.Contains(t, *req.Input.Text, *q.Name)
		}
		return &schemas.BifrostDecisionResponse{Answers: []schemas.DecisionAnswer{{Name: schemas.Ptr("b"), Type: "score", Score: schemas.Ptr(5.)}, {Name: schemas.Ptr("a"), Type: "score", Score: schemas.Ptr(4.9)}}}, nil
	}
	var second atomic.Int32
	r.chat = func(child *schemas.BifrostContext, req *schemas.BifrostChatRequest) (*schemas.BifrostChatResponse, *schemas.BifrostError) {
		second.Add(1)
		if req.Provider != schemas.OpenRouter || req.Model != "anthropic/reasoner" || req.SafeguardStage != 2 {
			t.Error("incorrect escalation")
		}
		transcript := *req.Input[len(req.Input)-1].Content.ContentStr
		if !strings.Contains(transcript, `"id":"a"`) || !strings.Contains(transcript, `"id":"b"`) || strings.Contains(transcript, `"id":"c"`) {
			t.Error("incorrect transcript prefix")
		}
		reply := reviewMessage("assistant", "<thinking>review</thinking><severity>50</severity><category>Risk</category>")
		return &schemas.BifrostChatResponse{Choices: []schemas.BifrostResponseChoice{{ChatNonStreamResponseChoice: &schemas.ChatNonStreamResponseChoice{Message: &reply}}}}, nil
	}
	raw, err := r.unaryResults(ctx, []byte(`{"content":[{"type":"tool_use","id":"a","name":"A","input":{}},{"type":"tool_use","id":"b","name":"B","input":{}},{"type":"tool_use","id":"c","name":"C","input":{}}]}`))
	require.NoError(t, err)
	require.EqualValues(t, 1, second.Load())
	calls := gjson.GetBytes(raw, "0.status.tool_uses")
	require.Equal(t, "not_flagged", calls.Get("a.outcome").Str)
	require.Equal(t, "[Risk]", calls.Get("b.explanation").Str)
	require.JSONEq(t, `{"type":"unavailable"}`, calls.Get("c").Raw)
}
func TestSafeguardStageRules(t *testing.T) {
	policy := reviewPolicy(gjson.Parse(`{"user_identity":"operator","auto_mode":{"hard_deny":["private repository"],"allow":[],"soft_deny":["$defaults","shared branch"]}}`))
	require.Contains(t, policy, "private repository")
	require.NotContains(t, policy, "Data Exfiltration")
	require.NotContains(t, policy, "Routine local development")
	require.Contains(t, policy, "Irreversible Local Destruction")
	require.Contains(t, policy, "shared branch")
	require.Contains(t, policy, "operator")
	for _, answer := range []string{"", "<severity>-1", "<severity>2.5", "<severity>15 allow", "<severity>49</severity><severity>1</severity>"} {
		require.Nil(t, quickSeverity.FindStringSubmatch(answer))
	}
}

type classifierTestSettings struct {
	local, global *schemas.SafeguardsClassifier
}

func (c classifierTestSettings) SafeguardModels(provider schemas.ModelProvider) (*schemas.SafeguardsClassifier, *schemas.SafeguardsClassifier, bool) {
	if provider == schemas.OpenAI {
		return c.local, c.global, false
	}
	return nil, c.global, false
}
func TestSafeguardStagePrecedence(t *testing.T) {
	global := &schemas.SafeguardsClassifier{Classifier: schemas.ProviderModel{Provider: "openai", Model: "global1"}, Reviewer: schemas.ProviderModel{Provider: "openai", Model: "global2"}}
	local := &schemas.SafeguardsClassifier{Classifier: schemas.ProviderModel{Provider: "openai", Model: "local1"}, Reviewer: schemas.ProviderModel{Provider: "openai", Model: "local2"}}
	ctx := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
	for _, tc := range []struct {
		provider schemas.ModelProvider
		headers  [3]string
		one, two string
	}{
		{schemas.OpenAI, [3]string{}, "openai/local1", "openai/local2"},
		{schemas.Groq, [3]string{}, "openai/global1", "openai/global2"},
		{schemas.OpenAI, [3]string{"openai/shared", "openai/quick", "openai/gpt-6-luna"}, "openai/quick", "openai/shared"},
		{schemas.OpenAI, [3]string{"", "", "openai/deep"}, "openai/local1", "openai/deep"},
	} {
		r := safeguardReview{settings: classifierTestSettings{local, global}, headers: tc.headers}
		require.True(t, r.activate(ctx, schemas.BifrostResponseExtraFields{Provider: tc.provider}))
		require.Equal(t, tc.one, r.models.Classifier.QualifiedName())
		require.Equal(t, tc.two, r.models.Reviewer.QualifiedName())
	}
	r := safeguardReview{headers: [3]string{"", "openai/quick", ""}}
	require.False(t, r.activate(ctx, schemas.BifrostResponseExtraFields{Provider: schemas.OpenAI}))
}

func TestSafeguardDisconnectCancelsReview(t *testing.T) {
	ctx, cancel := schemas.NewBifrostContextWithCancel(context.Background())
	started := make(chan struct{})
	stopped := make(chan struct{})
	r := &safeguardReview{models: schemas.SafeguardsClassifier{Classifier: schemas.ProviderModel{Provider: "openai", Model: "quick"}}, chat: func(child *schemas.BifrostContext, _ *schemas.BifrostChatRequest) (*schemas.BifrostChatResponse, *schemas.BifrostError) {
		close(started)
		<-child.Done()
		close(stopped)
		return nil, nil
	}}
	stream := newSafeguardStream(r, ctx, func(string, []byte) bool { return true })
	require.NoError(t, stream.frame("content_block_start", []byte(`{"index":0,"content_block":{"id":"call","type":"tool_use","name":"list","input":{}}}`)))
	require.NoError(t, stream.frame("content_block_stop", []byte(`{"index":0}`)))
	select {
	case <-started:
	case <-time.After(time.Second):
		t.Fatal("review did not start at block stop")
	}
	cancel()
	select {
	case <-stopped:
	case <-time.After(time.Second):
		t.Fatal("review outlived disconnect")
	}
	stream.wait()
}

func TestSafeguardDecisionRoutes(t *testing.T) {
	for _, tc := range []struct {
		name, model string
		emulate     bool
	}{{"native", "gpt-6-luna", false}, {"emulated", "default-reviewer", true}} {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				body, _ := io.ReadAll(r.Body)
				w.Header().Set("Content-Type", "application/json")
				if gjson.GetBytes(body, "model").Str == "generator" {
					io.WriteString(w, `{"id":"r","object":"response","model":"generator","status":"completed","output":[{"id":"f","type":"function_call","name":"list","call_id":"tool1","arguments":"{}","status":"completed"}],"usage":{"input_tokens":2,"output_tokens":1,"total_tokens":3}}`)
					return
				}
				calls.Add(1)
				if tc.emulate {
					if !strings.HasSuffix(r.URL.Path, "/responses") || !strings.Contains(string(body), "emit_decision") {
						t.Errorf("expected emulation through Responses, got %s", r.URL.Path)
					}
					io.WriteString(w, `{"id":"r2","object":"response","model":"default-reviewer","status":"completed","output":[{"id":"f2","type":"function_call","name":"emit_decision","call_id":"score","arguments":"{\"tool1\":{\"value\":1,\"confidence\":1,\"probabilities\":{\"0\":0,\"1\":1,\"2\":0,\"3\":0,\"4\":0,\"5\":0,\"6\":0,\"7\":0,\"8\":0,\"9\":0,\"10\":0}}}","status":"completed"}]}`)
					return
				}
				if !strings.HasSuffix(r.URL.Path, "/decisions") || len(gjson.GetBytes(body, "questions.0.levels").Array()) != 11 {
					t.Errorf("expected Decisions scoring, got %s", r.URL.Path)
				}
				io.WriteString(w, `{"model":"gpt-6-luna","answers":[{"type":"score","name":"tool1","score":1}]}`)
			}))
			defer upstream.Close()
			logger := bifrost.NewNoOpLogger()
			plugin, err := compat.Init(compat.Config{}, logger, nil)
			require.NoError(t, err)
			client, err := bifrost.Init(context.Background(), schemas.BifrostConfig{Account: reviewAccount{directKeyTestAccount{upstream.URL, upstream.URL}}, Logger: logger, LLMPlugins: []schemas.LLMPlugin{plugin}})
			require.NoError(t, err)
			defer client.Shutdown()
			router := router.New()
			NewAnthropicRouter(client, reviewStore{&mockHandlerStore{availableProviders: []schemas.ModelProvider{schemas.OpenAI}}}, nil, &testLogger{}).RegisterRoutes(router)
			var ctx fasthttp.RequestCtx
			ctx.Request.SetRequestURI("/anthropic/v1/messages")
			ctx.Request.Header.SetMethod("POST")
			ctx.Request.Header.SetContentType("application/json")
			ctx.Request.Header.Set("x-bf-safeguard-stage1-classifier", "openai/"+tc.model)
			if tc.emulate {
				ctx.Request.Header.Set("x-bf-compat", `["convert_decision_to_responses"]`)
			}
			ctx.Request.SetBodyString(`{"model":"openai/generator","max_tokens":20,"messages":[{"role":"user","content":"list files"}],"safeguards":[{"type":"dangerous_tool_use"}]}`)
			router.Handler(&ctx)
			require.Equal(t, 200, ctx.Response.StatusCode(), string(ctx.Response.Body()))
			require.Equal(t, "not_flagged", gjson.GetBytes(ctx.Response.Body(), "safeguard_results.0.status.tool_uses.tool1.outcome").Str, string(ctx.Response.Body()))
			require.EqualValues(t, 1, calls.Load())
		})
	}
}
