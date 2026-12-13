"""Upload locked FINAL TEST results (40/40) to Weights & Biases via pure-Python GraphQL.

Uses pure Python `requests` directly against `https://api.wandb.ai/graphql`
(avoiding Windows Smart App Control blocks on `wandb-core.exe`).

Performs two clean, non-destructive W&B updates:
1. Patches `final_test/*` summary fields onto each of the 40 completed training
   runs in `huynhnhatminh20102005-sai-gon-university-/Pyramid` so TEST F1/P/R
   appear right alongside VALID F1 in the main Runs table.
2. Upserts a single audit run `FINAL_TEST_LOCKED_40_RUNS` (group `FINAL_TEST`)
   storing all 40 per-run scores, grouped Mean +/- Std summaries, and locked
   SHA-256 dataset/checkpoint digests in its config & summary.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import requests

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
PYRAMID_ROOT = WORKSPACE_ROOT / "Pyramid"
FINAL_EVAL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = FINAL_EVAL_DIR / "results"

ENTITY = "huynhnhatminh20102005-sai-gon-university-"
PROJECT = "Pyramid"
GRAPHQL_URL = "https://api.wandb.ai/graphql"

sys.path.insert(0, str(PYRAMID_ROOT))
from runs.wandb_auth import ensure_wandb_credentials  # noqa: E402


def gql(session: requests.Session, query: str, variables: dict) -> dict:
    resp = session.post(GRAPHQL_URL, json={"query": query, "variables": variables}, timeout=30)
    if not resp.ok:
        raise RuntimeError(f"W&B HTTP {resp.status_code}: {resp.text[:500]}")
    data = resp.json()
    if data.get("errors"):
        raise RuntimeError(f"W&B GraphQL error: {data['errors']}")
    return data["data"]


def fetch_all_runs(session: requests.Session) -> list[dict]:
    query = """
    query Runs($entity: String!, $project: String!, $after: String) {
      project(entityName: $entity, name: $project) {
        runs(first: 100, after: $after) {
          edges {
            node {
              id
              name
              displayName
              state
              createdAt
              summaryMetrics
            }
          }
          pageInfo {
            hasNextPage
            endCursor
          }
        }
      }
    }
    """
    out: list[dict] = []
    cursor = None
    while True:
        data = gql(session, query, {"entity": ENTITY, "project": PROJECT, "after": cursor})
        runs_conn = data["project"]["runs"]
        for edge in runs_conn["edges"]:
            node = edge["node"]
            raw_sum = node.get("summaryMetrics")
            if isinstance(raw_sum, str) and raw_sum.strip():
                try:
                    node["summary"] = json.loads(raw_sum)
                except json.JSONDecodeError:
                    node["summary"] = {}
            elif isinstance(raw_sum, dict):
                node["summary"] = raw_sum
            else:
                node["summary"] = {}
            out.append(node)
        page = runs_conn["pageInfo"]
        if not page["hasNextPage"]:
            break
        cursor = page["endCursor"]
    return out


def _normalize_name(name: str) -> str:
    return name.strip().lower().replace("-", "_")


def _pick_best_matching_run(candidates: list[dict]) -> dict | None:
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    def score(run: dict) -> tuple[int, int, float, str]:
        s = run.get("summary") or {}
        state_ok = 1 if run.get("state") == "finished" else 0
        stop_ok = 1 if (
            str(s.get("stop_reason", "")).upper() == "EARLY_STOP"
            or str(s.get("status", "")).upper() == "EARLY_STOP"
            or bool(s.get("early_stopped", False))
        ) else 0
        best_v = float(
            s.get("best_valid_f1")
            or s.get("valid/best_f1")
            or s.get("best_f1")
            or s.get("valid/f1")
            or 0.0
        )
        return (state_ok, stop_ok, best_v, str(run.get("createdAt") or ""))

    return max(candidates, key=score)


def match_runs(all_runs: list[dict], rows: list[dict]) -> dict[str, dict]:
    by_norm: dict[str, list[dict]] = {}
    for r in all_runs:
        dname = r.get("displayName") or r.get("name") or ""
        by_norm.setdefault(_normalize_name(dname), []).append(r)

    aliases = {"r0_seed42": "r0_ep200_seed42"}
    matched: dict[str, dict] = {}
    for row in rows:
        rid = row["run_id"]
        norm = _normalize_name(rid)
        cands = list(by_norm.get(norm, []))
        if not cands and norm in aliases:
            cands = list(by_norm.get(aliases[norm], []))
        if not cands:
            for r in all_runs:
                rname = _normalize_name(r.get("displayName") or r.get("name") or "")
                if rname == norm or rname.startswith(norm + "_") or rname.endswith("_" + norm):
                    cands.append(r)
        picked = _pick_best_matching_run(cands)
        if picked is not None:
            matched[rid] = picked
    return matched


UPSERT_BUCKET_MUTATION = """
mutation UpsertBucket(
  $entity: String!,
  $project: String!,
  $name: String!,
  $displayName: String,
  $groupName: String,
  $jobType: String,
  $config: JSONString,
  $summaryMetrics: JSONString,
  $notes: String
) {
  upsertBucket(input: {
    entityName: $entity,
    modelName: $project,
    name: $name,
    displayName: $displayName,
    groupName: $groupName,
    jobType: $jobType,
    config: $config,
    summaryMetrics: $summaryMetrics,
    notes: $notes
  }) {
    bucket {
      id
      name
      displayName
      state
    }
  }
}
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Upload locked FINAL TEST results to W&B via GraphQL.")
    parser.add_argument("--dry-run", action="store_true", help="Match runs only; do not write to W&B.")
    parser.add_argument("--skip-patch", action="store_true", help="Skip patching individual training runs.")
    parser.add_argument("--skip-summary-run", action="store_true", help="Skip creating FINAL_TEST_LOCKED summary run.")
    args = parser.parse_args()

    json_path = RESULTS_DIR / "final_test_results_v1.json"
    if not json_path.is_file():
        raise FileNotFoundError(f"Missing {json_path}")

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    rows = payload["results"]
    test_sha = payload["dataset_sha256"]["test"]
    print(f"Loaded {len(rows)} FINAL TEST results from {json_path.name} (test SHA={test_sha[:12]}...)", flush=True)

    key = ensure_wandb_credentials(persist=False)
    if not key:
        raise RuntimeError("W&B API key not found via runs.wandb_auth.ensure_wandb_credentials().")

    session = requests.Session()
    session.auth = ("api", key)
    session.headers["Content-Type"] = "application/json"

    all_runs = fetch_all_runs(session)
    print(f"Fetched {len(all_runs)} total runs from {ENTITY}/{PROJECT}.", flush=True)

    matched = match_runs(all_runs, rows)
    print(f"Matched {len(matched)}/{len(rows)} existing W&B training runs.", flush=True)
    unmatched = [r["run_id"] for r in rows if r["run_id"] not in matched]
    if unmatched:
        print(f"Unmatched run_ids ({len(unmatched)}): {unmatched}", flush=True)

    if args.dry_run:
        matched_ids = {m["name"] for m in matched.values()}
        extra_wb = [(r["name"], r.get("displayName"), r.get("state")) for r in all_runs if r["name"] not in matched_ids]
        if extra_wb:
            print(f"Unmatched W&B runs in project ({len(extra_wb)}): {extra_wb}")
        for r in rows:
            m = matched.get(r["run_id"])
            if m:
                print(f"  {r['run_id']:24s} -> {m['name']} ({m['displayName']}, state={m['state']})")
            else:
                print(f"  {r['run_id']:24s} -> NO MATCH")
        return 0

    # 1. Patch individual training runs
    if not args.skip_patch:
        patched = 0
        for row in rows:
            rid = row["run_id"]
            wb_run = matched.get(rid)
            if wb_run is None:
                continue
            new_summary = dict(wb_run["summary"])
            new_summary["final_test/f1"] = float(row["f1"])
            new_summary["final_test/precision"] = float(row["precision"])
            new_summary["final_test/recall"] = float(row["recall"])
            new_summary["final_test/f1_pct"] = round(float(row["f1"]) * 100.0, 2)
            new_summary["final_test/precision_pct"] = round(float(row["precision"]) * 100.0, 2)
            new_summary["final_test/recall_pct"] = round(float(row["recall"]) * 100.0, 2)
            new_summary["final_test/test_sha256"] = test_sha
            new_summary["final_test/checkpoint_sha256"] = row["checkpoint_sha256"]
            new_summary["final_test/protocol"] = "protocol_clean_v1"

            gql(session, UPSERT_BUCKET_MUTATION, {
                "entity": ENTITY,
                "project": PROJECT,
                "name": wb_run["name"],
                "summaryMetrics": json.dumps(new_summary),
            })
            patched += 1
        print(f"[PATCHED] Updated final_test/* summary on {patched}/{len(rows)} W&B runs.", flush=True)

    # 2. Upsert consolidated audit summary run
    if not args.skip_summary_run:
        by_family: dict[str, list[dict]] = {}
        for r in rows:
            by_family.setdefault(r["family"], []).append(r)

        family_summary = {}
        for fam, items in by_family.items():
            f1s = [x["f1"] * 100.0 for x in items]
            ps = [x["precision"] * 100.0 for x in items]
            rs = [x["recall"] * 100.0 for x in items]
            family_summary[fam] = {
                "group": items[0]["group"],
                "n_seeds": len(items),
                "test_p_mean_pct": round(statistics.mean(ps), 2),
                "test_r_mean_pct": round(statistics.mean(rs), 2),
                "test_f1_mean_pct": round(statistics.mean(f1s), 2),
                "test_f1_std_pct": round(statistics.stdev(f1s), 2) if len(items) > 1 else 0.0,
            }

        best_row = max(rows, key=lambda x: x["f1"])
        summary_dict = {
            "final_test/total_runs": len(rows),
            "final_test/best_overall_run_id": best_row["run_id"],
            "final_test/best_overall_f1_pct": round(best_row["f1"] * 100.0, 2),
            "final_test/test_sha256": test_sha,
            "final_test/protocol": "protocol_clean_v1",
            "final_test/families": family_summary,
            "final_test/per_run_f1_pct": {r["run_id"]: round(r["f1"] * 100.0, 2) for r in rows},
        }
        config_dict = {
            "protocol": {"value": "protocol_clean_v1"},
            "total_runs_evaluated": {"value": len(rows)},
            "dataset_sha256": {"value": payload["dataset_sha256"]},
            "evaluated_at": {"value": payload.get("evaluated_at")},
        }
        res = gql(session, UPSERT_BUCKET_MUTATION, {
            "entity": ENTITY,
            "project": PROJECT,
            "name": "final_test_locked_40_runs_v1",
            "displayName": f"FINAL_TEST_LOCKED_{len(rows)}_RUNS",
            "groupName": "FINAL_TEST",
            "jobType": "final_test_evaluation",
            "config": json.dumps(config_dict),
            "summaryMetrics": json.dumps(summary_dict),
            "notes": f"Locked one-shot GENIA protocol_clean_v1 FINAL TEST ({len(rows)}/40 runs). test.GENIA.json SHA-256: {test_sha}",
        })
        b = res["upsertBucket"]["bucket"]
        print(f"[LOGGED] Upserted W&B audit run '{b['displayName']}' (id={b['name']}, state={b['state']}).", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
