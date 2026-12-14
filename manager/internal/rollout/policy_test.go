package rollout

import "testing"

func TestPolicyOrdinalAndLag(t *testing.T) {
	n, err := policyOrdinal("v12")
	if err != nil || n != 12 {
		t.Fatalf("got %d %v", n, err)
	}
	if err := checkPolicyLag("v3", "v5", 2); err != nil {
		t.Fatal(err)
	}
	if err := checkPolicyLag("v2", "v5", 2); err == nil {
		t.Fatal("expected lag error")
	}
	if err := checkPolicyLag("", "v5", 2); err != nil {
		t.Fatal(err)
	}
}
