package cli

import (
	"testing"
	"time"

	"github.com/ramsterr/Wombat/internal/config"
	"github.com/ramsterr/Wombat/internal/session"
)

func soloAgentForTest(t *testing.T) (*config.Config, *session.Session) {
	t.Helper()
	t.Setenv("WOMBAT_HOME", t.TempDir())
	cfg := config.Defaults()
	cfg.Provider = "ollama"
	cfg.Model = "llama3"
	cfg.Checkpoints = false
	cfg.Orchestrator = false
	cfg.ToolProfile = "solo"
	dir := t.TempDir()
	sess, err := session.Create(dir, "ollama", "llama3", "visual")
	if err != nil {
		t.Fatal(err)
	}
	return cfg, sess
}

func TestBuildAgentVisualGuardDefaults(t *testing.T) {
	cfg, sess := soloAgentForTest(t)
	ag, err := buildAgent(cfg, runOpts{
		profile: "solo", stopCheck: "python3 check.py",
		stopFollowups: -1, maxEditCycles: -2,
	}, sess, newPrompter(false, false, cfg))
	if err != nil {
		t.Fatal(err)
	}
	defer ag.Env.CloseMCP()
	if ag.StopCheck != "python3 check.py" {
		t.Fatalf("stop check = %q", ag.StopCheck)
	}
	if ag.StopFollowups != 2 {
		t.Fatalf("followups = %d, want 2", ag.StopFollowups)
	}
	if ag.StopTimeout != 300*time.Second {
		t.Fatalf("timeout = %s, want 300s", ag.StopTimeout)
	}
	if ag.MaxEditCycles != 3 {
		t.Fatalf("edit cycles = %d, want 3 with a stop check", ag.MaxEditCycles)
	}
}

func TestBuildAgentVisualGuardOverrides(t *testing.T) {
	cfg, sess := soloAgentForTest(t)
	ag, err := buildAgent(cfg, runOpts{
		profile: "solo", stopCheck: "true",
		stopFollowups: 1, stopTimeout: 30, maxEditCycles: -1,
	}, sess, newPrompter(false, false, cfg))
	if err != nil {
		t.Fatal(err)
	}
	defer ag.Env.CloseMCP()
	if ag.StopFollowups != 1 || ag.StopTimeout != 30*time.Second {
		t.Fatalf("followups=%d timeout=%s", ag.StopFollowups, ag.StopTimeout)
	}
	if ag.MaxEditCycles != -1 {
		t.Fatalf("edit cycles = %d, want -1", ag.MaxEditCycles)
	}
}

func TestBuildAgentNoGateKeepsEditBudgetOff(t *testing.T) {
	cfg, sess := soloAgentForTest(t)
	cfg.StopCheck = ""
	ag, err := buildAgent(cfg, runOpts{profile: "solo", stopFollowups: -1, maxEditCycles: -2},
		sess, newPrompter(false, false, cfg))
	if err != nil {
		t.Fatal(err)
	}
	defer ag.Env.CloseMCP()
	if ag.StopCheck != "" || ag.MaxEditCycles != 0 {
		t.Fatalf("gate=%q edits=%d, want disabled", ag.StopCheck, ag.MaxEditCycles)
	}
}
