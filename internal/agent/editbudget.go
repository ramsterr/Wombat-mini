package agent

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/ramsterr/Wombat/internal/llm"
)

var generatorExtensions = map[string]bool{
	".py": true, ".sh": true, ".bash": true, ".js": true, ".mjs": true,
	".cjs": true, ".ts": true, ".rb": true, ".go": true, ".lua": true,
	".tex": true, ".typ": true, ".html": true, ".htm": true,
}

var patchPathPattern = regexp.MustCompile(`(?m)^(?:\*\*\* (?:Add|Update|Delete) File: |(?:\+\+\+|---) [ab]/)(.+)$`)

// editCycleLimit returns the effective cap. A negative value disables it.
func (a *Agent) editCycleLimit() int {
	switch {
	case a.MaxEditCycles < 0:
		return 0
	case a.MaxEditCycles > 0:
		return a.MaxEditCycles
	default:
		return 0
	}
}

// mutationPath is the file a write, edit, or patch call changes. Bash is
// handled by command text because a shell can touch several files.
func mutationPath(tc llm.ToolCall) string {
	switch tc.Name {
	case "write", "edit":
		for _, key := range []string{"path", "file_path"} {
			if path := strings.TrimSpace(toolArg(tc, key)); path != "" {
				return path
			}
		}
	case "apply_patch":
		if m := patchPathPattern.FindStringSubmatch(tc.Arguments); len(m) > 1 {
			return strings.TrimSpace(m[1])
		}
	}
	for _, key := range []string{"output", "output_path", "target"} {
		if path := strings.TrimSpace(toolArg(tc, key)); path != "" {
			return path
		}
	}
	return ""
}

func isGeneratorPath(path string) bool {
	if path == "" {
		return false
	}
	return generatorExtensions[strings.ToLower(filepath.Ext(path))]
}

func sameDir(a, b string) bool {
	if a == "" || b == "" {
		return false
	}
	return filepath.Dir(filepath.Clean(a)) == filepath.Dir(filepath.Clean(b))
}

// trackGenerator remembers a script the model wrote. When a deliverable
// appears in the same directory, the script becomes part of the edit budget.
func (a *Agent) trackGenerator(path string) {
	if !isGeneratorPath(path) || a.generatorScripts == nil {
		return
	}
	a.generatorScripts[filepath.Clean(path)] = true
}

// editBudgetBlocked counts mutations of the deliverable and its generator.
// A read or an inspection does not count; a generation or a layout fix does.
func (a *Agent) editBudgetBlocked(tc llm.ToolCall) string {
	if !isMutatingTool(tc) {
		return ""
	}
	a.budgetMu.Lock()
	defer a.budgetMu.Unlock()
	if a.protectedFiles == nil {
		a.protectedFiles = map[string]bool{}
	}
	if a.generatorScripts == nil {
		a.generatorScripts = map[string]bool{}
	}
	target := artifactTarget(tc)
	path := mutationPath(tc)
	if target != "" {
		a.protectLocked(target)
		a.artifactActive = target
	}
	// A generator often names its output before the output exists. Treat the
	// path in the script as the deliverable so it, and the script, are
	// counted immediately.
	if target == "" && path != "" && isGeneratorPath(path) {
		if out := artifactInScriptContent(tc); out != "" {
			target = out
			a.protectLocked(out)
			a.artifactActive = out
		}
	}
	if target == "" && tc.Name == "bash" {
		command := toolArg(tc, "command")
		for script := range a.generatorScripts {
			if strings.Contains(command, script) || strings.Contains(command, filepath.Base(script)) {
				if out := a.artifactFromScript(script); out != "" {
					target = out
					a.protectLocked(out)
					a.artifactActive = out
					break
				}
			}
		}
	}
	if path != "" {
		a.trackGenerator(path)
		if a.artifactActive != "" && (isGeneratorPath(path) || sameDir(path, a.artifactActive)) {
			a.protectLocked(path)
		}
	}
	// Once a deliverable exists, scripts written this run and living beside
	// it, or naming it, are generators even if they were written before the
	// deliverable.
	if a.artifactActive != "" {
		for script := range a.generatorScripts {
			if sameDir(script, a.artifactActive) || a.scriptMentions(script, a.artifactActive) {
				a.protectLocked(script)
			}
		}
	}
	if !a.isProtectedMutationLocked(tc) {
		return ""
	}
	limit := a.editCycleLimit()
	if limit <= 0 {
		return ""
	}
	a.editCycles++
	if a.editCycles > limit {
		a.editBudgetHit = true
		a.Trace.Emit("edit_budget_exhausted", map[string]any{
			"cycles": a.editCycles, "limit": limit, "path": path,
		})
		return fmt.Sprintf(
			"error: the edit budget is exhausted (%d edit cycles for this deliverable and its generator). "+
				"Stop now: the declared check runs at the next stop, and a real failure reopens the budget. Do not restyle.",
			limit)
	}
	return ""
}

// EditBudgetError is the structured outcome when a visual loop runs out of
// allowed mutations without a passing check.
type EditBudgetError struct {
	Cycles int
	Limit  int
}

func (e *EditBudgetError) Error() string {
	if e == nil {
		return "edit budget exhausted"
	}
	return fmt.Sprintf("edit budget exhausted after %d of %d allowed deliverable mutations; stop and keep the best result", e.Cycles, e.Limit)
}

func (a *Agent) editBudgetExhausted() (bool, int, int) {
	a.budgetMu.Lock()
	defer a.budgetMu.Unlock()
	return a.editBudgetHit, a.editCycles, a.editCycleLimit()
}

func (a *Agent) protectLocked(path string) {
	if a.protectedFiles == nil {
		a.protectedFiles = map[string]bool{}
	}
	a.protectedFiles[filepath.Clean(path)] = true
}

// artifactInScriptContent finds a media output path in the content a write or
// edit is about to save.
func artifactInScriptContent(tc llm.ToolCall) string {
	var body string
	switch tc.Name {
	case "write":
		body = toolArg(tc, "content")
	case "edit":
		body = toolArg(tc, "new_string")
	case "apply_patch":
		body = tc.Arguments
	}
	matches := artifactPathPattern.FindAllString(body, -1)
	if len(matches) == 0 {
		return ""
	}
	return matches[len(matches)-1]
}

// artifactFromScript reads a tracked generator and finds the output it names.
func (a *Agent) artifactFromScript(script string) string {
	if a.Env == nil || a.Env.Dir == "" {
		return ""
	}
	path := script
	if !filepath.IsAbs(path) {
		path = filepath.Join(a.Env.Dir, path)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	matches := artifactPathPattern.FindAllString(string(data), -1)
	if len(matches) == 0 {
		return ""
	}
	return matches[len(matches)-1]
}

// scriptMentions reports whether a generator script names the deliverable.
// It catches a root-level generator that writes out/foo.pdf.
func (a *Agent) scriptMentions(script, artifact string) bool {
	if a.Env == nil || a.Env.Dir == "" {
		return false
	}
	path := script
	if !filepath.IsAbs(path) {
		path = filepath.Join(a.Env.Dir, path)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return false
	}
	base := filepath.Base(artifact)
	clean := filepath.Clean(artifact)
	return strings.Contains(string(data), base) || strings.Contains(string(data), clean)
}

// isProtectedMutationLocked reports whether a mutating call touches the
// deliverable or a generator script. The caller holds budgetMu.
func (a *Agent) isProtectedMutationLocked(tc llm.ToolCall) bool {
	if !isMutatingTool(tc) {
		return false
	}
	if artifactTarget(tc) != "" {
		return true
	}
	path := filepath.Clean(mutationPath(tc))
	if path != "" && a.protectedFiles[path] {
		return true
	}
	if tc.Name == "bash" {
		command := toolArg(tc, "command")
		for protected := range a.protectedFiles {
			if strings.Contains(command, protected) || strings.Contains(command, filepath.Base(protected)) {
				return true
			}
		}
	}
	return false
}
