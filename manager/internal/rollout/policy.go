package rollout

import (
	"fmt"
	"strconv"
	"strings"
)

// policyOrdinal parses versions like "v0", "v12", or bare integers.
func policyOrdinal(version string) (int, error) {
	v := strings.TrimSpace(version)
	if v == "" {
		return 0, fmt.Errorf("empty policy_version")
	}
	if strings.HasPrefix(v, "v") || strings.HasPrefix(v, "V") {
		v = v[1:]
	}
	n, err := strconv.Atoi(v)
	if err != nil {
		return 0, fmt.Errorf("unparseable policy_version %q", version)
	}
	return n, nil
}

func checkPolicyLag(requested, current string, maxLag int) error {
	if requested == "" {
		return nil
	}
	reqN, err := policyOrdinal(requested)
	if err != nil {
		return err
	}
	curN, err := policyOrdinal(current)
	if err != nil {
		return err
	}
	lag := curN - reqN
	if lag > maxLag {
		return fmt.Errorf("%w: requested %s is %d behind current %s (max_lag=%d)",
			ErrPolicyTooOld, requested, lag, current, maxLag)
	}
	return nil
}
