"""Full output quality check — prints COMPLETE model output for every scenario."""
import requests
import json
import time
import sys

BASE = "http://localhost:8100/api/v1/cases/case0001/chat/turn"

scenarios = [
    ("S1: Targeted Slice", "Retrieve axial slice 100 and analyze cyst findings on this slice.", 6),
    ("S2: Patient Overview", "Give me a comprehensive overview of this patient's lung condition.", 6),
    ("S3: Multi-view Analysis", "Perform a comprehensive analysis of cyst findings across all views.", 8),
    ("S4: Risk Assessment", "What are the most concerning findings for this patient? Please provide follow-up recommendations.", 8),
    ("S5: Laterality", "Compare cyst distribution between left and right lungs. Is there laterality?", 4),
    ("S6: Lesion Details", "List the top 5 largest cysts with their volume and location.", 4),
    ("S7: Multi-target", "Show axial slice 150 with all lesion types overlaid and analyze the findings.", 6),
]

results = []
for name, q, steps in scenarios:
    sep = "=" * 80
    print(f"\n{sep}")
    print(f"  {name}")
    print(f"  Q: {q}")
    print(sep)
    t0 = time.time()
    try:
        r = requests.post(
            BASE,
            json={"question": q, "history": [], "max_steps": steps, "debug": True},
            timeout=180,
        )
        elapsed = time.time() - t0
        d = r.json()
        ans = d.get("answer", "")
        imgs = d.get("images", [])
        overlay = [i for i in imgs if isinstance(i, dict) and i.get("variant") == "overlay"]
        raw_imgs = [i for i in imgs if isinstance(i, dict) and i.get("variant") == "raw"]
        traces = d.get("tool_traces", [])
        safety = d.get("safety_flags", []) or []

        print(f"\n  Time: {elapsed:.1f}s")
        print(f"  Answer: {len(ans)} chars | Markdown: {'##' in ans} | Bullets: {'*' in ans}")
        print(f"  Images: {len(imgs)} ({len(overlay)} overlay, {len(raw_imgs)} raw)")
        print(f"  Tools: {len(traces)}")
        for t in traces:
            a = json.dumps(t["arguments"])
            if len(a) > 80:
                a = a[:77] + "..."
            print(f"    [{t['tool_name']}] args={a} ok={t['success']}")
        print(f"  Flags: {safety}")

        # --- FULL ANSWER ---
        print(f"\n  {'─'*60}")
        print(f"  FULL ANSWER ({len(ans)} chars):")
        print(f"  {'─'*60}")
        for line in ans.split("\n"):
            print(f"  | {line}")
        print(f"  {'─'*60}")

        # Quality checks
        issues = []
        if len(ans) < 50:
            issues.append("TOO_SHORT")
        if "\n" not in ans:
            issues.append("NO_NEWLINES")
        if "tool_call_used" not in safety and "llm_answer_used" not in safety:
            issues.append("NO_FLAGS")
        if name in ("S1: Targeted Slice", "S7: Multi-target") and len(overlay) == 0:
            issues.append("MISSING_OVERLAY")
        if name == "S3: Multi-view Analysis" and len(overlay) < 2:
            issues.append("FEW_OVERLAYS")
        if "print(" in ans or "tool_code" in ans:
            issues.append("TOOL_CODE_LEAK")
        # Check repetition
        lines = [l.strip() for l in ans.split("\n") if l.strip()]
        if len(lines) > 5:
            unique = set(lines)
            if len(unique) < len(lines) * 0.5:
                issues.append("REPETITIVE")

        status = "PASS" if not issues else "FAIL"
        print(f"\n  RESULT: {status}")
        if issues:
            print(f"  ISSUES: {issues}")
        results.append((name, status, elapsed, len(ans), len(overlay), issues))

    except Exception as e:
        elapsed = time.time() - t0
        results.append((name, "ERROR", elapsed, 0, 0, [str(e)]))
        print(f"\n  ERROR after {elapsed:.1f}s: {e}")
    time.sleep(1)

# Summary
print(f"\n{'=' * 80}")
print("FINAL SUMMARY")
print("=" * 80)
for name, status, elapsed, ans_len, ov, issues in results:
    iss = f" {issues}" if issues else ""
    print(f"  {status:5s} | {elapsed:5.1f}s | ans={ans_len:5d}c ov={ov} | {name}{iss}")

passed = sum(1 for _, s, *_ in results if s == "PASS")
print(f"\n  === {passed}/{len(results)} PASS ===")
