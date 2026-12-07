package tools

import (
	"context"
	"time"
)

// RunCheck runs a declared project check under the same policy and permission
// gates as the bash tool: search scope, dangerous commands, read-only mode,
// and the user's permission decision. It is the stop gate's execution path, so
// a check cannot bypass a restriction the model would hit.
func (e *Env) RunCheck(ctx context.Context, command string, timeout time.Duration) CommandResult {
	if e == nil {
		return RunCommand(ctx, nil, command, timeout)
	}
	if err := e.checkPolicy("bash", command); err != nil {
		return CommandResult{Err: err}
	}
	if err := e.checkShellWriteIsolation(command); err != nil {
		return CommandResult{Err: err}
	}
	if err := checkSearchScope(e, command); err != nil {
		return CommandResult{Err: err}
	}
	if err := e.guardDangerous(command); err != nil {
		return CommandResult{Err: err}
	}
	if err := e.permit("bash", command); err != nil {
		return CommandResult{Err: err}
	}
	return RunCommand(ctx, e, command, timeout)
}
