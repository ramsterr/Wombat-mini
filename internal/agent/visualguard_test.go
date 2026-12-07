package agent

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/ramsterr/Wombat/internal/llm"
	"github.com/ramsterr/Wombat/internal/tools"
	"github.com/ramsterr/Wombat/internal/trace"
)

func guardTestAgent(t *testing.T, steps ...scriptStep) (*Agent, *scriptProvider, string) {
	t.Helper()
	a, _, dir, _, _ := newTestAgent(t, true)
	prov := &scriptProvider{steps: steps}
	a.Provider = prov
	a.MaxSteps = 0
	return a, prov, dir
}

func TestVisualStopGatePassesWithoutAnotherCall(t *testing.T) {
	a, prov, dir := guardTestAgent(t, scriptStep{result: &llm.Result{Content: "done"}})
	a.StopCheck = "true"
	tracePath := filepath.Join(dir, "events.jsonl")
	tr, err := trace.Open(tracePath)
	if err != nil {
		t.Fatal(err)
	}
	defer tr.Close()
	a.Trace = tr
	if err := a.Run(context.Background(), "build it"); err != nil {
		t.Fatal(err)
	}
	if len(prov.reqs) != 1 {
		t.Fatalf("model calls = %d, want 1", len(prov.reqs))
	}
	data, err := os.ReadFile(tracePath)
	if err != nil {
		t.Fatal(err)
	}
	for _, kind := range []string{"stop_check_start", "stop_check_pass"} {
		if !strings.Contains(string(data), `"kind":"`+kind+`"`) {
			t.Errorf("trace is missing %s", kind)
		}
	}
}

func TestVisualStopGateInjectsExactTailAndAllowsFix(t *testing.T) {
	a, prov, dir := guardTestAgent(t,
		scriptStep{result: &llm.Result{Content: "done"}},
		scriptStep{result: &llm.Result{ToolCalls: []llm.ToolCall{
			toolCall("w1", "write", `{"path":"ready.txt","content":"READY"}`),
		}}},
		scriptStep{result: &llm.Result{Content: "done"}},
	)
	a.StopCheck = `grep -q READY ready.txt || { echo "FAIL: READY missing"; exit 1; }`
	if err := a.Run(context.Background(), "make ready.txt"); err != nil {
		t.Fatal(err)
	}
	if len(prov.reqs) != 3 {
		t.Fatalf("model calls = %d, want 3", len(prov.reqs))
	}
	last := lastMessage(prov.reqs[1].Messages)
	if last.Role != "user" || !strings.Contains(last.Content, "stop check failed") {
		t.Fatalf("failure tail was not injected: %+v", last)
	}
	if !strings.Contains(last.Content, "FAIL: READY missing") {
		t.Fatalf("exact tail missing: %s", last.Content)
	}
	if _, err := os.Stat(filepath.Join(dir, "ready.txt")); err != nil {
		t.Fatal(err)
	}
}

func TestVisualStopGateCapsFollowups(t *testing.T) {
	a, prov, _ := guardTestAgent(t,
		scriptStep{result: &llm.Result{Content: "done"}},
		scriptStep{result: &llm.Result{Content: "done"}},
		scriptStep{result: &llm.Result{Content: "done"}},
		scriptStep{result: &llm.Result{Content: "done"}},
	)
	a.StopCheck = `echo "FAIL: still broken"; exit 1`
	a.StopFollowups = 2
	err := a.Run(context.Background(), "fix")
	var gateErr *StopGateError
	if !errors.As(err, &gateErr) {
		t.Fatalf("error = %v, want *StopGateError", err)
	}
	if gateErr.Followups != 2 {
		t.Fatalf("followups = %d, want 2", gateErr.Followups)
	}
	if len(prov.reqs) != 3 {
		t.Fatalf("model calls = %d, want 3", len(prov.reqs))
	}
	if !strings.Contains(gateErr.Error(), "FAIL: still broken") {
		t.Fatalf("structured failure missing tail: %v", gateErr)
	}
}

func TestVisualStopGateTimeoutIsStructured(t *testing.T) {
	a, prov, _ := guardTestAgent(t, scriptStep{result: &llm.Result{Content: "done"}})
	a.StopCheck = "sleep 2"
	a.StopTimeout = 50 * time.Millisecond
	err := a.Run(context.Background(), "sleepy")
	var gateErr *StopGateError
	if !errors.As(err, &gateErr) {
		t.Fatalf("error = %v, want *StopGateError", err)
	}
	if !strings.Contains(gateErr.Reason, "timed out") {
		t.Fatalf("reason = %q", gateErr.Reason)
	}
	if len(prov.reqs) != 1 {
		t.Fatalf("model calls = %d; a timeout must not loop", len(prov.reqs))
	}
}

func TestVisualStopGateMissingCommandIsStructured(t *testing.T) {
	a, prov, _ := guardTestAgent(t, scriptStep{result: &llm.Result{Content: "done"}})
	a.StopCheck = "wombat-visual-check-that-does-not-exist"
	err := a.Run(context.Background(), "run")
	var gateErr *StopGateError
	if !errors.As(err, &gateErr) {
		t.Fatalf("error = %v, want *StopGateError", err)
	}
	if !strings.Contains(gateErr.Reason, "not found") {
		t.Fatalf("reason = %q", gateErr.Reason)
	}
	if len(prov.reqs) != 1 {
		t.Fatalf("model calls = %d; a missing command must not loop", len(prov.reqs))
	}
}

func TestVisualEditBudgetStopsPolish(t *testing.T) {
	a, prov, dir := guardTestAgent(t,
		scriptStep{result: &llm.Result{ToolCalls: []llm.ToolCall{
			toolCall("g1", "write", `{"path":"gen.py","content":"print('one') # out/out.png"}`),
		}}},
		scriptStep{result: &llm.Result{ToolCalls: []llm.ToolCall{
			toolCall("a1", "write", `{"path":"out/out.png","content":"v1"}`),
		}}},
		scriptStep{result: &llm.Result{ToolCalls: []llm.ToolCall{
			toolCall("g2", "edit", `{"path":"gen.py","old_string":"one","new_string":"two"}`),
		}}},
		scriptStep{result: &llm.Result{ToolCalls: []llm.ToolCall{
			toolCall("g3", "edit", `{"path":"gen.py","old_string":"two","new_string":"three"}`),
		}}},
		scriptStep{result: &llm.Result{Content: "done"}},
	)
	a.MaxEditCycles = 3
	a.StopCheck = "true"
	if err := a.Run(context.Background(), "generate"); err != nil {
		t.Fatal(err)
	}
	if len(prov.reqs) != 4 {
		t.Fatalf("model calls = %d, want 4 (the gate ends the run)", len(prov.reqs))
	}
	if !verificationResult(t, a, "edit budget is exhausted") {
		t.Fatal("the fourth protected mutation should be blocked")
	}
	data, err := os.ReadFile(filepath.Join(dir, "gen.py"))
	if err != nil {
		t.Fatal(err)
	}
	if string(data) != "print('two') # out/out.png" {
		t.Fatalf("blocked edit still ran: %q", data)
	}
}

func TestVisualPostPassDenyAndRequirementReset(t *testing.T) {
	a, _, dir := guardTestAgent(t)
	a.budgetMu.Lock()
	a.stopGatePassed = true
	a.artifactActive = "out.pdf"
	a.budgetMu.Unlock()
	write := toolCall("w1", "write", `{"path":"out.pdf","content":"first"}`)
	blocked := a.callTool(context.Background(), write, false)
	if !strings.Contains(blocked.content, "stop gate passed") {
		t.Fatalf("post-pass write was not blocked: %s", blocked.content)
	}
	if _, err := os.Stat(filepath.Join(dir, "out.pdf")); !os.IsNotExist(err) {
		t.Fatal("blocked write created the artifact")
	}
	if !a.acceptRequirementFailure("[requirement failed: page 2 is blank]") {
		t.Fatal("named failure did not clear the gate")
	}
	allowed := a.callTool(context.Background(), write, false)
	if strings.HasPrefix(allowed.content, "error:") {
		t.Fatalf("allowed write failed: %s", allowed.content)
	}
}

func TestVisualStopCheckRunsThroughBashPolicy(t *testing.T) {
	a, _, _ := guardTestAgent(t, scriptStep{result: &llm.Result{Content: "done"}})
	a.Env.Permit = func(kind, detail string) tools.Decision {
		return tools.Decision{Allow: false, Feedback: "no checks today"}
	}
	a.StopCheck = "true"
	err := a.Run(context.Background(), "run")
	var gateErr *StopGateError
	if !errors.As(err, &gateErr) {
		t.Fatalf("error = %v, want *StopGateError", err)
	}
	if !strings.Contains(gateErr.Reason, "could not run") {
		t.Fatalf("reason = %q", gateErr.Reason)
	}
}

func TestVisualGateKeepsSoloPrompt(t *testing.T) {
	a, prov, _ := guardTestAgent(t, scriptStep{result: &llm.Result{Content: "done"}})
	a.Solo = true
	a.StopCheck = "true"
	if err := a.Run(context.Background(), "build"); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(prov.reqs[0].System, "solo mode") {
		t.Fatal("solo prompt was not used")
	}
	if !strings.Contains(prov.reqs[0].System, "declared check runs once") {
		t.Fatal("stop-check note was not added")
	}
}

func TestVisualStopCheckFailureReopensEditBudget(t *testing.T) {
	a, prov, dir := guardTestAgent(t,
		scriptStep{result: &llm.Result{ToolCalls: []llm.ToolCall{
			toolCall("g1", "write", `{"path":"gen.py","content":"print('one') # out/out.png"}`),
		}}},
		scriptStep{result: &llm.Result{ToolCalls: []llm.ToolCall{
			toolCall("a1", "write", `{"path":"out/out.png","content":"v1"}`),
		}}},
		scriptStep{result: &llm.Result{ToolCalls: []llm.ToolCall{
			toolCall("g2", "edit", `{"path":"gen.py","old_string":"one","new_string":"two"}`),
		}}},
		scriptStep{result: &llm.Result{Content: "done"}},
		scriptStep{result: &llm.Result{ToolCalls: []llm.ToolCall{
			toolCall("fix", "write", `{"path":"fixed.txt","content":"ok"}`),
		}}},
		scriptStep{result: &llm.Result{Content: "done"}},
	)
	a.MaxEditCycles = 3
	a.StopCheck = "test -f fixed.txt"
	if err := a.Run(context.Background(), "generate then fix"); err != nil {
		t.Fatal(err)
	}
	if len(prov.reqs) != 6 {
		t.Fatalf("model calls = %d, want 6", len(prov.reqs))
	}
	if _, err := os.Stat(filepath.Join(dir, "fixed.txt")); err != nil {
		t.Fatalf("the post-check fix did not run: %v", err)
	}
}

func TestVisualEditBudgetHardStopsWithoutCheck(t *testing.T) {
	a, prov, dir := guardTestAgent(t,
		scriptStep{result: &llm.Result{ToolCalls: []llm.ToolCall{
			toolCall("g1", "write", `{"path":"gen.py","content":"print('one') # out/out.png"}`),
		}}},
		scriptStep{result: &llm.Result{ToolCalls: []llm.ToolCall{
			toolCall("a1", "write", `{"path":"out/out.png","content":"v1"}`),
		}}},
		scriptStep{result: &llm.Result{ToolCalls: []llm.ToolCall{
			toolCall("g2", "edit", `{"path":"gen.py","old_string":"one","new_string":"two"}`),
		}}},
		scriptStep{result: &llm.Result{ToolCalls: []llm.ToolCall{
			toolCall("g3", "edit", `{"path":"gen.py","old_string":"two","new_string":"three"}`),
		}}},
	)
	a.MaxEditCycles = 3
	err := a.Run(context.Background(), "generate")
	var budgetErr *EditBudgetError
	if !errors.As(err, &budgetErr) {
		t.Fatalf("error = %v, want *EditBudgetError", err)
	}
	if len(prov.reqs) != 4 {
		t.Fatalf("model calls = %d, want 4", len(prov.reqs))
	}
	data, readErr := os.ReadFile(filepath.Join(dir, "gen.py"))
	if readErr != nil {
		t.Fatal(readErr)
	}
	if string(data) != "print('two') # out/out.png" {
		t.Fatalf("blocked edit still ran: %q", data)
	}
}
