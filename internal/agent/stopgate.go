package agent

import (
	"context"
	"fmt"
	"path/filepath"
	"strings"
	"time"

	"github.com/ramsterr/Wombat/internal/llm"
	"github.com/ramsterr/Wombat/internal/tools"
)

const (
	// defaultStopFollowups is how many automatic fixes follow a failed check.
	defaultStopFollowups = 2
	// defaultStopTimeout bounds a check that does not declare a timeout.
	defaultStopTimeout = 5 * time.Minute
	// stopFailureTailBytes is how much of the failing output is injected. The
	// model needs the real error, not a summary, but not the whole log.
	stopFailureTailBytes = 6000
	// stopFailureTailLines is the line cap for the same tail.
	stopFailureTailLines = 80
)

// StopGateError is the structured outcome of a run whose declared check did
// not pass. It carries the exact command and output so a headless caller can
// report why the task failed without parsing the transcript.
type StopGateError struct {
	Reason    string
	Command   string
	Output    string
	Followups int
	TracePath string
}

func (e *StopGateError) Error() string {
	if e == nil {
		return "verification failed"
	}
	var b strings.Builder
	b.WriteString("verification failed: ")
	b.WriteString(strings.TrimSpace(e.Reason))
	if e.Command != "" {
		b.WriteString(" (check: ")
		b.WriteString(e.Command)
		b.WriteString(")")
	}
	if e.Followups > 0 {
		b.WriteString(fmt.Sprintf(" after %d follow-up(s)", e.Followups))
	}
	if tail := strings.TrimSpace(e.Output); tail != "" {
		b.WriteString("\n")
		b.WriteString(failureTail(tail))
	}
	if e.TracePath != "" {
		b.WriteString("\n[trace: ")
		b.WriteString(e.TracePath)
		b.WriteString("]")
	}
	return b.String()
}

// stopFollowupLimit returns the configured cap, defaulting to two.
func (a *Agent) stopFollowupLimit() int {
	if a.StopFollowups > 0 {
		return a.StopFollowups
	}
	return defaultStopFollowups
}

func (a *Agent) stopCheckTimeout() time.Duration {
	if a.StopTimeout > 0 {
		return a.StopTimeout
	}
	return defaultStopTimeout
}

// finishStopGate runs the declared check when the model has stopped. It
// returns done=true when the run may return, retry=true when a failure tail
// was injected for one more fix, and a *StopGateError when the gate gave up.
func (a *Agent) finishStopGate(ctx context.Context) (done, retry bool, err error) {
	command := strings.TrimSpace(a.StopCheck)
	if command == "" {
		return true, false, nil
	}
	a.budgetMu.Lock()
	passed := a.stopGatePassed
	a.budgetMu.Unlock()
	if passed {
		return true, false, nil
	}
	a.budgetMu.Lock()
	if a.stopGateActive {
		a.budgetMu.Unlock()
		return false, false, &StopGateError{
			Reason: "the stop check re-entered itself", Command: command,
			TracePath: a.TracePath,
		}
	}
	a.stopGateActive = true
	a.budgetMu.Unlock()
	defer func() {
		a.budgetMu.Lock()
		a.stopGateActive = false
		a.budgetMu.Unlock()
	}()

	a.Trace.Emit("stop_check_start", map[string]any{"command": command})
	start := time.Now()
	var result tools.CommandResult
	if a.Env != nil {
		result = a.Env.RunCheck(ctx, command, a.stopCheckTimeout())
	} else {
		result = tools.RunCommand(ctx, nil, command, a.stopCheckTimeout())
	}
	output := result.Display()
	if !result.Failed() {
		a.budgetMu.Lock()
		a.stopGatePassed = true
		a.budgetMu.Unlock()
		a.Trace.Emit("stop_check_pass", map[string]any{
			"command":     command,
			"duration_ms": time.Since(start).Milliseconds(),
		})
		return true, false, nil
	}
	a.Trace.Emit("stop_check_fail", map[string]any{
		"command":     command,
		"duration_ms": time.Since(start).Milliseconds(),
		"exit_code":   result.ExitCode,
		"timed_out":   result.TimedOut,
		"output":      failureTail(output),
	})
	a.budgetMu.Lock()
	a.stopOutput = output
	a.budgetMu.Unlock()

	// A check that could not run says nothing about the work. Report a
	// structured failure instead of letting the model chase a broken gate.
	if result.TimedOut || result.Err != nil || result.ExitCode == 126 || result.ExitCode == 127 {
		reason := "the stop check could not run"
		switch {
		case result.TimedOut:
			reason = fmt.Sprintf("the stop check timed out after %s", a.stopCheckTimeout())
		case result.Err != nil:
			reason = "the stop check could not run: " + result.Err.Error()
		case result.ExitCode == 127:
			reason = "the stop check command was not found (exit 127)"
		case result.ExitCode == 126:
			reason = "the stop check command was not executable (exit 126)"
		}
		return false, false, a.stopFailure(reason, command, output)
	}

	if a.stopFollowupCount() >= a.stopFollowupLimit() {
		return false, false, a.stopFailure(
			fmt.Sprintf("the stop check still fails after %d follow-up(s)", a.stopFollowupsUsed),
			command, output)
	}

	a.budgetMu.Lock()
	a.stopFollowupsUsed++
	n := a.stopFollowupsUsed
	// A real check failure is a named requirement failure: give the fix a
	// fresh edit budget. The follow-up cap still bounds the total.
	a.editCycles = 0
	a.editBudgetHit = false
	a.budgetMu.Unlock()
	a.Trace.Emit("edit_budget_reset", map[string]any{"reason": "stop check failed"})
	a.Trace.Emit("stop_followup", map[string]any{"attempt": n, "command": command})
	_ = a.Sess.Append(llm.Message{
		Role: "user",
		Content: fmt.Sprintf(
			"The stop check failed (exit %d). This is the exact output tail, not a summary:\n\n%s\n\n"+
				"Fix exactly this failure, then stop. Do not inspect or restyle the artifact for any other reason. "+
				"This is follow-up %d of %d.",
			result.ExitCode, failureTail(output), n, a.stopFollowupLimit()),
	})
	return false, true, nil
}

// finishStepLimitStopGate runs the gate when the step cap ends the run. There
// is no turn left for a fix, so a failure is structured.
func (a *Agent) finishStepLimitStopGate(ctx context.Context) error {
	done, retry, err := a.finishStopGate(ctx)
	if err != nil {
		return err
	}
	if done {
		return nil
	}
	if retry {
		return a.stopFailure("the step limit was reached with a failing stop check", a.StopCheck, a.lastStopOutput())
	}
	return nil
}

func (a *Agent) stopFollowupCount() int {
	a.budgetMu.Lock()
	defer a.budgetMu.Unlock()
	return a.stopFollowupsUsed
}

func (a *Agent) lastStopOutput() string {
	a.budgetMu.Lock()
	defer a.budgetMu.Unlock()
	return a.stopOutput
}

func (a *Agent) stopFailure(reason, command, output string) *StopGateError {
	a.Trace.Emit("stop_gate_failed", map[string]any{
		"reason": reason, "command": command,
	})
	return &StopGateError{
		Reason:    reason,
		Command:   command,
		Output:    output,
		Followups: a.stopFollowupCount(),
		TracePath: a.TracePath,
	}
}

// failureTail keeps the end of a command's output: the failing assertion or
// compiler error is almost always there, and the beginning is boilerplate.
func failureTail(output string) string {
	output = strings.TrimSpace(output)
	if output == "" {
		return "(no output)"
	}
	lines := strings.Split(output, "\n")
	truncated := false
	if len(lines) > stopFailureTailLines {
		lines = lines[len(lines)-stopFailureTailLines:]
		truncated = true
	}
	tail := strings.Join(lines, "\n")
	if len(tail) > stopFailureTailBytes {
		tail = tail[len(tail)-stopFailureTailBytes:]
		truncated = true
	}
	if truncated {
		tail = "…[earlier output omitted]\n" + tail
	}
	return tail
}

// hasRequirementFailure reports whether a message names a failed requirement.
// The task harness may inject `[requirement failed: ...]`; the model can send
// the same marker. Only a named failure reopens a passed gate.
func hasRequirementFailure(text string) bool {
	return strings.Contains(strings.ToLower(text), "[requirement failed:")
}

// acceptRequirementFailure clears a passed stop gate and resets the edit
// budget when the failure is named. This is the only way to edit the
// deliverable after the gate passed.
func (a *Agent) acceptRequirementFailure(text string) bool {
	if !hasRequirementFailure(text) {
		return false
	}
	a.budgetMu.Lock()
	wasPassed := a.stopGatePassed
	a.stopGatePassed = false
	a.editCycles = 0
	a.verifySinceChange = 0
	a.verificationPassed = false
	a.inspectCalls = 0
	a.budgetMu.Unlock()
	if wasPassed {
		a.Trace.Emit("requirement_failed", map[string]any{"message": tools.Truncate(text, 400, 0, 2000)})
	}
	return wasPassed
}

// artifactInspection reports whether a call only looks at the active artifact.
func (a *Agent) artifactInspection(tc llm.ToolCall) bool {
	target := inspectionTarget(tc)
	if target == "" {
		return false
	}
	a.budgetMu.Lock()
	active := a.artifactActive
	protected := make([]string, 0, len(a.protectedFiles))
	for path := range a.protectedFiles {
		protected = append(protected, path)
	}
	a.budgetMu.Unlock()
	if active != "" && sameArtifact(target, active) {
		return true
	}
	for _, path := range protected {
		if sameArtifact(target, path) {
			return true
		}
	}
	return false
}

// inspectionTarget finds the file a read-only call is about. Writes are
// handled by artifactTarget; this covers reads and shell inspections, which
// artifactTarget deliberately ignores.
func inspectionTarget(tc llm.ToolCall) string {
	switch tc.Name {
	case "read":
		for _, key := range []string{"path", "file_path"} {
			if path := toolArg(tc, key); path != "" {
				return path
			}
		}
	case "bash":
		command := toolArg(tc, "command")
		if command == "" || tools.MayMutate(command) {
			return ""
		}
		if matches := artifactPathPattern.FindAllString(command, -1); len(matches) > 0 {
			return matches[len(matches)-1]
		}
	}
	return ""
}

func sameArtifact(a, b string) bool {
	a = filepath.Clean(strings.TrimSpace(a))
	b = filepath.Clean(strings.TrimSpace(b))
	if a == b {
		return true
	}
	return filepath.Base(a) == filepath.Base(b) && (strings.HasSuffix(a, b) || strings.HasSuffix(b, a))
}

// postPassBlocked denies edits and artifact inspections after the stop gate
// passed. The gate is the authority; polish and re-inspection are not.
func (a *Agent) postPassBlocked(tc llm.ToolCall) string {
	a.budgetMu.Lock()
	passed := a.stopGatePassed
	a.budgetMu.Unlock()
	if !passed {
		return ""
	}
	switch tc.Name {
	case "write", "edit", "apply_patch":
		if target := artifactTarget(tc); target != "" || a.isProtectedMutation(tc) {
			return "error: the stop gate passed. Do not edit the deliverable or its generator. " +
				"If a requirement is still false, send a message containing [requirement failed: ...] and name it."
		}
	case "read":
		if a.artifactInspection(tc) {
			return "error: the stop gate passed. Do not inspect the artifact again. " +
				"If a requirement is still false, send a message containing [requirement failed: ...] and name it."
		}
	case "bash":
		command := toolArg(tc, "command")
		if command == "" {
			return ""
		}
		if !tools.MayMutate(command) && a.artifactInspection(tc) {
			return "error: the stop gate passed. Do not inspect the artifact again. " +
				"If a requirement is still false, send a message containing [requirement failed: ...] and name it."
		}
	}
	return ""
}

// isProtectedMutation reports whether a call mutates the deliverable or one
// of the generator scripts tracked for this run.
func (a *Agent) isProtectedMutation(tc llm.ToolCall) bool {
	if !isMutatingTool(tc) {
		return false
	}
	if target := artifactTarget(tc); target != "" {
		return true
	}
	a.budgetMu.Lock()
	defer a.budgetMu.Unlock()
	for path := range a.protectedFiles {
		if commandMentions(tc, path) || mutationPath(tc) == path {
			return true
		}
	}
	return false
}

func commandMentions(tc llm.ToolCall, path string) bool {
	if tc.Name != "bash" || path == "" {
		return false
	}
	return strings.Contains(toolArg(tc, "command"), path)
}
