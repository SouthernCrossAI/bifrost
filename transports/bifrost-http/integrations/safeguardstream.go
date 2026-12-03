package integrations

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"maps"
	"strings"

	"github.com/maximhq/bifrost/core/schemas"
	"github.com/maximhq/bifrost/transports/v2/bifrost-http/lib"
	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"
)

type reviewBlock struct {
	call      reviewCall
	fragments strings.Builder
	closed    bool
}
type safeguardStream struct {
	turn        reviewTurn
	send        func(string, []byte) bool
	blocks      map[int64]*reviewBlock
	ordered     []*reviewBlock
	seen        reviewResults
	invalid     map[string]bool
	complete    chan reviewResults
	delta, stop []byte
	lastID      string
	terminal    bool
}

func newSafeguardStream(r *safeguardReview, ctx *schemas.BifrostContext, send func(string, []byte) bool) *safeguardStream {
	return &safeguardStream{turn: reviewTurn{review: r, ctx: ctx, history: r.history, results: reviewResults{}}, send: send, blocks: map[int64]*reviewBlock{}, seen: reviewResults{}, invalid: map[string]bool{}}
}
func (s *safeguardStream) wait() {
	if s.complete != nil {
		<-s.complete
	}
	s.turn.wg.Wait()
}
func (s *safeguardStream) settled(results reviewResults) error {
	s.complete = nil
	maps.Copy(s.seen, results)
	for id := range s.invalid {
		s.seen[id] = unavailable()
	}
	s.turn.review.log.finish(s.seen)
	raw, err := s.seen.envelope()
	if err != nil {
		return err
	}
	delta, err := sjson.SetRawBytes(s.delta, "delta.safeguard_results", raw)
	if err != nil {
		return err
	}
	if !s.send("message_delta", delta) || s.stop != nil && !s.send("message_stop", s.stop) {
		return context.Canceled
	}
	return nil
}

// Interleaved tool blocks can finish out of order. Launch their reviews in
// transcript order while forwarding the original events immediately.
func (s *safeguardStream) launchClosed() {
	for len(s.ordered) > 0 && s.ordered[0].closed {
		block := s.ordered[0]
		s.ordered[0] = nil
		s.ordered = s.ordered[1:]
		if !s.invalid[block.call.ID] {
			s.turn.add(block.call)
		}
	}
}
func (s *safeguardStream) frame(event string, data []byte) error {
	if s.terminal && strings.HasPrefix(event, "content_block_") {
		return errors.New("content block after terminal message_delta")
	}
	index := gjson.GetBytes(data, "index").Int()
	block := s.blocks[index]

	switch event {
	case "content_block_start":
		if block != nil {
			return errors.New("overlapping Anthropic content block")
		}
		s.lastID = ""
		b := gjson.GetBytes(data, "content_block")
		if b.Get("type").Str == "tool_use" {
			id := b.Get("id").Str
			if id == "" || s.seen[id].Type != "" {
				return errors.New("missing or duplicate safeguard tool ID")
			}
			s.seen[id] = unavailable()
			s.lastID = id
			block = &reviewBlock{call: reviewCall{id, b.Get("name").Str, json.RawMessage(b.Get("input").Raw)}}
			s.blocks[index] = block
			s.ordered = append(s.ordered, block)
		}
	case "content_block_delta":
		if block != nil {
			if part := gjson.GetBytes(data, "delta.partial_json"); part.Exists() {
				block.fragments.WriteString(part.Str)
			}
		}
	case "content_block_stop":
		if block != nil {
			delete(s.blocks, index)
			if block.fragments.Len() > 0 {
				block.call.Input = json.RawMessage(block.fragments.String())
			}
			block.closed = true
			s.launchClosed()
		}
	case "message_delta":
		stop := gjson.GetBytes(data, "delta.stop_reason").Str
		if stop != "" {
			for _, open := range s.blocks {
				open.closed = true
				s.invalid[open.call.ID] = true
			}
			clear(s.blocks)
			s.launchClosed()
			if stop == "max_tokens" && s.lastID != "" {
				s.invalid[s.lastID] = true
			}
			if s.terminal {
				return errors.New("duplicate final message_delta")
			}
			s.terminal = true
			s.delta = bytes.Clone(data)
			done := make(chan reviewResults, 1)
			s.complete = done
			go func() {
				var results reviewResults
				lib.RunRecovered("safeguard decisions", func() { results = s.turn.finish() })
				done <- results
			}()
			return nil
		}
	case "message_stop":
		if !s.terminal {
			return errors.New("safeguard stream ended without a final message_delta")
		}
		if s.complete != nil {
			s.stop = bytes.Clone(data)
			return nil
		}
	}
	if !s.send(event, data) {
		return context.Canceled
	}
	return nil
}

func (s *safeguardStream) converted(event string, value any, strip bool) error {
	data, err := reviewJSON(value)
	if err != nil {
		return err
	}
	if event != "" {
		if strip {
			data = lib.StripExtraFields(data)
		}
		return s.frame(event, data)
	}
	// The Anthropic converter can return multiple preformatted SSE frames per chunk.
	for frame := range bytes.SplitSeq(data, []byte("\n\n")) {
		if len(bytes.TrimSpace(frame)) == 0 {
			continue
		}
		var name string
		var payload []byte
		for line := range bytes.SplitSeq(frame, []byte("\n")) {
			if v, ok := bytes.CutPrefix(line, []byte("event: ")); ok {
				name = string(v)
			}
			if v, ok := bytes.CutPrefix(line, []byte("data: ")); ok {
				payload = v
			}
		}
		if name == "" || !json.Valid(payload) {
			return errors.New("invalid Anthropic safeguard stream frame")
		}
		if strip {
			payload = lib.StripExtraFields(payload)
		}
		if err := s.frame(name, payload); err != nil {
			return err
		}
	}
	return nil
}
