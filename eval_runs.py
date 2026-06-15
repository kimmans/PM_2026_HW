"""Aggregate evaluation — run after generate_vllm.py.

조건별(unconstrained / xgrammar)로:
  - invalid rate (JSON 파싱 실패 + 구조 검증 실패)        <- 핵심 지표
  - footprints similarity vs o4-mini reference (valid만)
  - activity coverage (jaccard)
  - replay F-score (valid만, K개 중 best/mean/min)
실행: python eval_runs.py
출력: results.csv, results_summary.json
"""
import json, glob, csv, statistics, os
from json2powl import json_to_powl, POWLValidationError
from evaluate import footprints_similarity, replay_fscore

BASE = "pmodel-collection/models"
test_ids = json.load(open("test_ids.json"))

rows = []
for cond in ["unconstrained", "xgrammar"]:
    for tid in test_ids:
        ns = {}
        exec(open(f"{BASE}/o4-mini/powl/{tid}.py").read(), ns)
        ref = ns["root"]
        for path in sorted(glob.glob(f"outputs/{cond}/{tid}_*.json")):
            k = path.split("_")[-1].split(".")[0]
            row = {"cond": cond, "tid": tid, "k": k, "valid": 0,
                   "sim": None, "acov": None, "fitness": None, "precision": None, "f1": None,
                   "error": ""}
            try:
                gen = json_to_powl(open(path).read())
                row["valid"] = 1
                row["sim"], row["acov"] = footprints_similarity(gen, ref)
                row["fitness"], row["precision"], row["f1"] = replay_fscore(gen, ref)
            except (POWLValidationError, Exception) as e:
                row["error"] = str(e)[:80]
            rows.append(row)

with open("results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader(); w.writerows(rows)

summary = {}
for cond in ["unconstrained", "xgrammar"]:
    r = [x for x in rows if x["cond"] == cond]
    valid = [x for x in r if x["valid"]]
    sims = [x["sim"] for x in valid]
    f1s = [x["f1"] for x in valid]
    # best-of-K per tid
    best = []
    for tid in test_ids:
        cand = [x["f1"] for x in valid if x["tid"] == tid]
        if cand: best.append(max(cand))
    summary[cond] = {
        "n_total": len(r), "n_valid": len(valid),
        "invalid_rate": round(1 - len(valid) / len(r), 3) if r else None,
        "sim_mean": round(statistics.mean(sims), 3) if sims else None,
        "sim_median": round(statistics.median(sims), 3) if sims else None,
        "f1_mean": round(statistics.mean(f1s), 3) if f1s else None,
        "f1_bestofK_mean": round(statistics.mean(best), 3) if best else None,
        "solved_descriptions": len(best),
    }
json.dump(summary, open("results_summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2, ensure_ascii=False))
