"""Comprehensive quality check for all 7 scenarios."""
import requests
import json
import time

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

print("=" * 80)
print("COMPREHENSIVE QUALITY CHECK - ALL 7 SCENARIOS")
print("=" * 80)

results = []
for name, q, steps in scenarios:
    print(f"\n{'=' * 80}")
    print(f"TESTING: {name}")
    print(f"Question: {q}")
    print("=" * 80)
    try:
        r = requests.post(BASE, json={"question": q, "history": [], "max_steps": steps, "debug": True}, timeout=180)
        d = r.json()
        ans = d.get("answer", "")
        imgs = d.get("images", [])
        overlay = [i for i in imgs if isinstance(i, dict) and i.get("variant") == "overlay"]
        raw_imgs = [i for i in imgs if isinstance(i, dict) and i.get("variant") == "raw"]
        traces = d.get("tool_traces", [])
        safety = d.get("safety_flags", []) or []

        print(f"Answer length: {len(ans)} chars")
        print(f"Has newlines (markdown): {chr(10) in ans}")
        print(f"Has ## headers: {'##' in ans}")
        print(f"Has bullet points: {'*' in ans or '-' in ans}")
        print(f"Images: {len(imgs)} total ({len(overlay)} overlay, {len(raw_imgs)} raw)")
        print(f"Tool traces: {len(traces)}")
        for t in traces:
            print(f"  - {t['tool_name']}({json.dumps(t['arguments'])[:80]}) -> success={t['success']}")
        print(f"Safety flags: {safety}")
        print()
        print("--- FULL ANSWER ---")
        print(ans[:1000])
        if len(ans) > 1000:
            print(f"... [{len(ans)-1000} more chars]")
        print("--- END ANSWER ---")

        # Quality checks
        issues = []
        if len(ans) < 50:
            issues.append("ANSWER_TOO_SHORT")
        if chr(10) not in ans:
            issues.append("NO_MARKDOWN_NEWLINES")
        if "tool_call_used" not in safety and "llm_answer_used" not in safety:
            issues.append("NO_FLAGS")
        if name in ("S1: Targeted Slice", "S7: Multi-target") and len(overlay) == 0:
            issues.append("NO_OVERLAY_IMAGES")
        if name == "S3: Multi-view Analysis" and len(overlay) < 2:
            issues.append("INSUFFICIENT_OVERLAY_IMAGES")
        if "print(" in ans or "tool_code" in ans:
            issues.append("RAW_TOOL_CODE_IN_ANSWER")
        if "I will" in ans and "call" in ans:
            issues.append("PLANNING_LEAKAGE")
        if "Let me" in ans and "tool" in ans:
            issues.append("PLANNING_LEAKAGE")

        status = "PASS" if not issues else "FAIL"
        if issues:
            print(f"ISSUES: {issues}")
        print(f"RESULT: {status}")
        results.append((name, status, issues))

    except Exception as e:
        results.append((name, "ERROR", [str(e)]))
        print(f"ERROR: {e}")
    time.sleep(1)

print(f"\n{'=' * 80}")
print("SUMMARY")
print("=" * 80)
for name, status, issues in results:
    issue_str = f" [{', '.join(issues)}]" if issues else ""
    print(f"  {status:5s} | {name}{issue_str}")

passed = sum(1 for _, s, _ in results if s == "PASS")
print(f"\n=== {passed}/{len(results)} PASS ===")
