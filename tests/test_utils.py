"""
tests/test_utils.py
─────────────────────────────────────────────────────────────────
Shared test utilities — assertion helpers, result tracking, printer.
No external dependencies.
─────────────────────────────────────────────────────────────────
"""

import traceback


class TestResult:
    def __init__(self, name):
        self.name    = name
        self.passed  = 0
        self.failed  = 0
        self.errors  = []

    def ok(self, label):
        self.passed += 1
        print(f"    ✓  {label}")

    def fail(self, label, detail=""):
        self.failed += 1
        msg = f"    ✗  {label}"
        if detail:
            msg += f"\n       → {detail}"
        print(msg)
        self.errors.append((label, detail))

    def check(self, condition, label, detail=""):
        if condition:
            self.ok(label)
        else:
            self.fail(label, detail)

    def summary(self):
        total  = self.passed + self.failed
        status = "PASS" if self.failed == 0 else "FAIL"
        print(f"\n  [{status}] {self.name} — {self.passed}/{total} passed")
        return self.failed == 0


def section(title):
    print(f"\n{'─'*60}")
    print(f"  {title}")
    print(f"{'─'*60}")


def run_test(name, fn, results_list):
    """Run a single test function, catch exceptions, record result."""
    r = TestResult(name)
    print(f"\n  Testing: {name}")
    try:
        fn(r)
    except Exception as e:
        r.fail("Unexpected exception", traceback.format_exc().strip().split("\n")[-1])
    results_list.append(r)
    return r.summary()


def final_summary(results_list):
    total_pass = sum(r.passed for r in results_list)
    total_fail = sum(r.failed for r in results_list)
    total      = total_pass + total_fail
    suites_ok  = sum(1 for r in results_list if r.failed == 0)

    print(f"\n{'═'*60}")
    print(f"  FINAL RESULTS")
    print(f"{'═'*60}")
    for r in results_list:
        status = "✓ PASS" if r.failed == 0 else "✗ FAIL"
        print(f"  {status}  {r.name}  ({r.passed}/{r.passed+r.failed})")
    print(f"{'─'*60}")
    print(f"  Suites  : {suites_ok}/{len(results_list)} passed")
    print(f"  Checks  : {total_pass}/{total} passed")
    if total_fail == 0:
        print(f"  Status  : ALL TESTS PASSED ✓")
    else:
        print(f"  Status  : {total_fail} CHECKS FAILED ✗")
    print(f"{'═'*60}")
    return total_fail == 0