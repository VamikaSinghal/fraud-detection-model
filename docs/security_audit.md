# Security review of the scoring service

_Sprint agent a13-security, 2026-11-28; corrected after an independent verification (section 11) on 2026-12-15, and
the correction checked and finished on 2026-12-25.
Reviewed: `src/fraud_detection/api.py`, the request log, model loading, the Dockerfile and `.dockerignore`,
`.github/workflows/ci.yml`, `uv.lock`, the working tree and the full git history. Starting point: commit `af9bdc1`
(sprint branch). Fixes are on branch `sprint/a13-security`, since merged into the sprint branch; the corrections are on
`sprint/a13-security-fix`. Data: the synthetic PaySim-shaped dataset from `fraud_detection.synth` and the baseline
model copied from the sprint baseline (HGB + isotonic calibrator + review band + OOD detector, 5-member ensemble).
Nothing here was run on real PaySim, and no number here is a benchmark. Every number comes from a command in the
"Reproduce" column. The tables are in `experiments/results/a13-security/`. The registry records are in
`experiments/registry/a13-security/`. The "before" records were made at commit `c23c827`, which still had the original
`api.py`; the "after" records were made at `328df35`, which has the fixes. All 12 records validate with
`fraud-registry validate --study a13-security`. The correction pass added a few cheap reruns, without registry records,
under `experiments/results/a13-security/verification/`: runs on the original code go through
`scripts/sprint/a13-security/at_commit.sh c23c827 ...`, which runs a script against that commit's `src/`. Since the
review, the sprint branch has also fixed the two root causes the review could not touch (`sequence.py` and
`schema.py`, commits `eb8430f` and `e058de3`); where that changes a statement, the text says so._

## 1. Summary: what matters most

1. **An unauthenticated caller could make the server hold about five bytes of heap for every byte it sends, before
   the API key is checked, even with a key configured (SEC-01, HIGH, fixed).** FastAPI reads and JSON-parses the
   whole request body before it runs the API-key dependency, and nothing in the stack limited the body size: uvicorn
   0.54 has no such option, and the app did not use one. With a wrong key, a 78 MB body cost 387 MB of Python heap and
   1.35 s of CPU before the 401, linear at about 5 heap bytes per body byte. The independent verification reproduced
   this with its own driver: a 17.8 MB body cost 92.3 MB of heap and 1.47 s of CPU before the 401 (about 5.2 bytes
   per byte). The "max 1000 transactions per request" check runs only after the whole list has been validated: an
   authorised 19.5 MB batch used 186 MB before its 413 (verification: 182.6 MB for 17.8 MB). **Not shown:** that a
   real server runs out of memory. Every measurement is at the ASGI level with bodies up to 78 MB, and no uvicorn or
   HTTP server was run, by me or by the verifier; exhausting an 8 GB host (one 1.6 GB body, or a handful of
   concurrent 300 MB ones) is a linear extrapolation. The HIGH rating rests on the measured cost per request and on
   that extrapolation. Fix: a pure-ASGI body limit (2 MiB default, `FRAUD_MAX_BODY_BYTES`). It refuses an oversized
   body before it is read or authenticated, and cuts off a chunked upload after 2 of its 40 chunks. After the fix,
   the same 78 MB body is refused with 413 after 2.3 MB of heap and 0.01 s of CPU (verification: 413 after 0 to
   3.2 MB). The worst case is now about 10 MB of heap per request, for a body just under the limit (a 1.95 MB body
   cost 9.7 MB).
2. **One row could change the decisions of most other rows in its batch, more of them the larger the batch (SEC-03,
   MEDIUM, new; fixed at the API, and the root cause since fixed in `sequence.py`).** The schema let `+inf` through
   (`ge=0` admits it, and `1e400`, which is valid JSON syntax, parses to it) and put no upper bound on `step`. The
   account-history features come from the batch itself, through an int64 sort key `codes * (max step + 2) + step` and
   one running sum over all accounts. One extra row with `step = 2**62 - 2` gives every fourth account the same key
   base, so unrelated accounts count each other's rows as history. In 5 random 500-row test batches the share of rows
   with a new destination fell from 0.956 to 0.009 and 2,343 of 2,473 legit decisions became `review` (review share
   1.1% to 94.8%). **How many decisions move depends on the batch size:** the independent verification found about
   77% on three 300-row batches, and rerunning the experiment on the original code with 5 batches per size moved 28%
   of the decisions at 100 rows, 78% at 300, 94% at 500 and 98% at 999, all to `review`. The same row without the
   trick changed nothing at any size. `step = 2**63 - 3` does much the same (52% to 96% over those sizes, all to
   `review` but one row at 999 rows, which went to `legit`) and drives counts as low as -491. An infinite amount
   gives every row sorted after it NaN history amounts and moved 0 to 5 decisions per 5 batches, in both directions.
   Fixed at the API boundary (finite money, at most 1e15; `step` at most 1e9). The bounds keep every feature finite
   but did not keep rows apart: under the shared running sum, amounts the API still accepts moved other accounts'
   prior amounts by rounding (independent verification: up to 0.17 with one 1e15 row and about 72 with 500). No
   decision changed in the batches checked: the verifier's three with one such row, and 21 API batches with 1, 50 or
   500 in the correction pass's rerun on the original code. The sprint branch has since fixed the root causes,
   including that one (per-account sums, `eb8430f`; a rank-based sort key and `schema.validate` refusing infinite
   amounts, `e058de3`), and at the corrected head (`75a61ee`) 1, 50 or 500 rows of 1e15 change nothing of the other
   rows in 27 batch configurations.
3. **The API is open by default and gives any caller a precise evasion oracle (SEC-02/09/10, MEDIUM).** With
   `FRAUD_API_KEY` unset or empty, every endpoint answers. The shipped container listens on 0.0.0.0, with no key, no
   rate limit and no concurrency limit. Any caller gets raw and calibrated probabilities, ensemble spread, OOD score
   and SHAP reasons, and `/health` publishes the threshold (0.6053), the review band ([0.0091, 0.9]) and whether auth
   is on. The threat model's "No raw score returned to end customers" is not something the code enforces. Partial
   fix: `FRAUD_REQUIRE_API_KEY=1` makes the scoring endpoints answer 503 until a key is set, and the Docker image
   now sets it. A consequence the first version of this document did not spell out: the run command that
   `make docker` printed when this review was written (`docker run -p 8000:8000 fraud-api`) started a container that
   answers 503 on every scoring call unless `-e FRAUD_API_KEY=...` is added (the Makefile is not this review's file;
   handed to its owner). Since `69eb23a` (merged in `c2aac5a`, 26 December 2026) `make docker` prints
   `docker run -p 127.0.0.1:8000:8000 -e FRAUD_API_KEY=<secret> fraud-api`.
   The cost figures behind SEC-10 (roughly 8 to 12 explained 1000-row batches per second fill 8 cores) are a few
   timings on a shared machine: an order of magnitude, not a capacity figure.
4. **The model fingerprint was not an identifier of the model (SEC-07, MEDIUM, new; fixed at integration, see the
   note at the end of SEC-07).** The same
   `best.joblib` fingerprints as `d26f74f8446a19e3` on the first load in a process and `14d996807a2b53a1` on every
   later load. The cause is that `pickle.dumps` memoises by object identity. The fingerprint also ignores the
   threshold, review band, calibrator and OOD detector, which decide the outcome. `X-Model-Fingerprint` therefore
   neither ties a decision to a decision rule nor detects a tampered file. `joblib.hash` of the estimator is stable
   (`717e60b3ac65d891` across loads and processes) for the served booster; for a random forest it gave a different
   value in each of 4 fresh processes (REP-04 in `docs/reproducibility_audit.md`). The independent verification
   reproduced both fingerprints exactly. Since the review, `lineage.py` has gained content identifiers that did not
   change with a reload in the reproducibility audit's checks (`estimator_fingerprint`, and `decision_fingerprint`,
   which also covers the decision rule), and since the integration of 25 December 2026 the API serves the second
   (`model_fingerprint` returns `decision_fingerprint`).
5. **Loading a model runs whatever is in the file, and nothing checks the file first (SEC-06, MEDIUM, opt-in fix).**
   A tampered `best.joblib` ran its payload, the API went on serving with status 200, and the fingerprint and
   estimator hash were identical to the genuine model's. `ensemble.joblib` was loaded whenever it existed, so
   anyone who can write to `models/` can drop one in, and the container ran as root with a writable model. Fix:
   optional `FRAUD_MODEL_SHA256` / `FRAUD_ENSEMBLE_SHA256` digest pins, checked on the bytes before unpickling. An
   unpinned ensemble is skipped when the model is pinned. The image now runs as an unprivileged user. The independent
   verification confirmed the fix by reading it and by reverting it (its tests then fail), but did not rerun the
   payload demo, so "the payload ran" rested on my run alone; the correction pass reran it on the corrected code with
   the same result (without a pin the payload runs and the fingerprint and estimator hash are unchanged; with a pin
   the API answers 503 and the payload does not run). Two small defects the verifier found in the fix are fixed: a
   non-ASCII pin made every request a 500 instead of a refusal, and a skipped ensemble left no log line.
6. **`/monitor` costs grow with the whole log, and one truncated line breaks it (SEC-05, MEDIUM, fixed).** The log
   gains 888 bytes per scored row and is never rotated. `/monitor` read the entire file for any window: on a
   100,000-row log (88.8 MB), `last=10` used 183 MB of heap, and `last=100000` used 562 MB and 11.5 s of CPU. A line
   cut short by a crash mid-write made `/monitor` answer 500 (JSONDecodeError) until it left the window. Fixed:
   `/monitor` now reads only the tail it needs, and malformed lines are counted and skipped. `last=10` now peaks at
   0.18 MB. The largest window still costs 512 MB and 8.5 to 10.2 s of CPU (three runs of the fixed code), because
   that is the window itself. The independent verification checked the new tail reader against a naive one on 300
   random files (0 mismatches) and did not rerun the heap and CPU figures.
7. **Checked and not found:** credentials in the tree or in 96 commits of history (0 hits with 13 high-signal
   patterns plus a generic rule; the scanner found 6 of 6 planted fakes); corruption of the log by concurrent
   writers (refuted, 0 bad lines in 80,000 concurrent writes); CORS or CSRF exposure; pickles among the benchmark
   downloads; and any published advisory against the locked versions of the serving stack (medium confidence, see
   section 7). None of these was checked by the independent verification.

Strength of these conclusions: the mechanisms of SEC-01, SEC-03, SEC-05, SEC-06 and SEC-07 are deterministic and
reproduce (statistically convincing as mechanisms). SEC-01, SEC-03 and SEC-07 were reproduced independently; SEC-05
was confirmed by code review, a fuzz test and a revert, and SEC-06 partially (code review and reverts; its payload
demo was rerun by the correction pass, not by the verifier). That SEC-01 takes a real server down is an
extrapolation (directionally suggestive). How many decisions SEC-03 moves depends on the batch size (28% to 98% from
100 to 999 rows) and comes from one model on one synthetic dataset: convincing for this data at a given size,
suggestive for any other. Most CPU and wall-clock figures were taken on a machine shared with about twenty agents
(load average 27 to 49 on 8 cores, swap nearly full; the cost runs' registry records note about 29). The correction
pass repeated the SHAP batch five times and the largest `/monitor` window twice, and their CPU times came out 10% to
45% lower than the first runs' (15% to 17% for `/monitor` on the same code). The machine load was not recorded with
those reruns, so this shows how far the timings move between runs, not how much load inflated the first ones. Treat
timings as orders of magnitude, and trust heap sizes and status codes more than timings. Nothing in this review was
run against a real HTTP server, a built Docker image or a CI run. The independent verification refuted none of the
findings; it confirmed SEC-01, SEC-02, SEC-03, SEC-04, SEC-05, SEC-07 and SEC-08, partially confirmed SEC-06 and the
rounding residual under SEC-03, and did not check SEC-09 to SEC-16, the Dockerfile or CI (section 11).

## 2. Scope and method

- **API probes** (`scripts/sprint/a13-security/probe_api.py`): FastAPI `TestClient` against the real app and the
  baseline bundle, with the log and the monitoring reference redirected to a temporary directory. Covered: the auth
  matrix (key unset / empty / set, for every route), what unauthenticated callers see, 38 malformed or extreme
  inputs (NaN, ±inf, 1e39, 1e300, -1, huge `step`, empty and 1001-row batches), whether auth runs before body
  parsing, CORS and simple cross-origin posts, request-id handling, a truncated log line, and concurrent batch
  requests. Each 500 was replayed through a client that re-raises, to name the server-side exception.
- **Batch contamination** (`batch_contamination.py`): a paired design. Each of 5 random 500-row test batches (seeds
  0-4, no labels sent) is scored alone, then again with one extra row put first. The extra row uses fresh accounts.
  Decisions and engineered features are compared over the original rows only. A control extra row with ordinary
  values measures the baseline effect.
- **Request cost** (`dos_cost.py`): one request per process, driven through the ASGI interface with a streaming
  `receive`, so the client holds no copy of the body. Peak Python heap was measured with `tracemalloc`, plus process
  CPU time. Covered: bodies of 10 to 400,000 rows with a wrong key, an authorised oversized batch, a 1000-row batch
  with and without SHAP, and `/monitor` on a 100,000-row log.
- **Model loading** (`pickle_load_demo.py`, `fingerprint_stability.py`): a harmless payload (it writes a marker
  file) wrapped around the genuine bundle in a temporary `models/`. Fingerprints were taken for first and later
  loads, in fresh subprocesses, and after a predict.
- **Secrets** (`secret_scan.py`): every added line of `git log -p --all` (all branches) and every tracked or
  unignored file. Matches are printed redacted (first four characters and the length), never the value. The scan
  also checks `.gitignore` coverage of common credential file names.
- **Dependencies** (`lock_closure.py`): the locked closure of base plus `serve` (what the image needs), and version
  checks against advisories I knew of or looked up (section 7). No vulnerability database was queried; `pip-audit`
  is not installed and none was added.
- **Code reading:** `api.py`, `predict.py`, `features.py`, `sequence.py`, `schema.py`, `lineage.py`, `release.py`,
  `monitor.py`, `ood.py`, the benchmark loaders, `site.py`, `dashboard.py`, `bench.py`, `Dockerfile`, CI and
  `Makefile`, plus FastAPI's request handler and Starlette's body-limit middleware in the installed versions.
- **Correction pass, 2026-12-15** (after the independent verification; results in
  `experiments/results/a13-security/verification/`, no registry records). On the original code, through
  `at_commit.sh c23c827`: `batch_contamination.py` at 100, 300, 500 and 999 rows (5 batches each; the 500-row run
  reproduces the first run's counts exactly) and `residual_check.py`, which puts 1, 50 or 500 rows of 1e15 on fresh
  accounts in front of test batches of 300, 500 and 999 rows (3 seeds) and compares the other rows' history features
  exactly. At the corrected head (`75a61ee`): `residual_check.py`, `pickle_load_demo.py`, `dos_cost.py explain`
  five times and `dos_cost.py monitor --last 100000` twice. Only `residual_head.json` records its commit; the other
  three files record neither a commit nor the machine load (they were committed in `35bad31`, whose only code change
  from `75a61ee` is a comment in `api.py`).
- **Second correction pass, 2026-12-25** (the first stopped at a usage limit before testing its work). Every number
  the first pass added was checked against its file in `verification/`, and the statements that did not match were
  corrected (listed at the end of section 11). The three tests the first pass added were run against targeted
  reverts in scratch copies of `src/`, and each failed for the reason it names. The branch was then merged with the
  sprint branch, which changed no code this review measures (in `src/`, only `explain.py`'s summary figure,
  `narrate.py`, `safety_evals.py` and `research_dashboard.py`), so nothing was rerun.

Not done: no real HTTP server was started and no Docker image was built (Docker is not installed here). Everything
ran at the ASGI level, which is where the vulnerable code paths are. `uvicorn --help` (0.54.0) lists no request-body
limit, so the ASGI-level results should carry over to uvicorn, but I did not measure that, and neither did the
independent verification.

## 3. Findings

Severity scale: **CRITICAL**, remote and without credentials, compromises decisions or data at scale. **HIGH**,
remote and unauthenticated loss of availability or of decision integrity in the shipped configuration. **MEDIUM**,
needs some access (a key, a row in someone else's batch, write access to `models/`) or a particular deployment, or
breaks a traceability claim the project makes. **LOW**, defence in depth, error handling or minor disclosure.
**NOT AN ISSUE**, tested and refuted, or checked and fine.

| ID | Severity | Finding | Evidence | Reproduce | Status | Independent verification |
|---|---|---|---|---|---|---|
| SEC-01 | HIGH | No request-body limit; the body is parsed before auth; the 1000-row cap runs after full validation | Wrong key: 1.95 / 19.5 / 78 MB bodies → 401 after 9.7 / 96.6 / 386.5 MB heap (4.96 bytes per body byte), 1.35 s CPU at 78 MB. Malformed JSON with a wrong key → 422, so parsing happens before auth. Authorised 100,000 rows (19.5 MB) → 413 after 186 MB. `api.py:214-217` (old). ASGI level only; that a real server runs out of memory is a linear extrapolation, not an observation | `dos_cost.py body --rows N --key wrong\|right`; `probe_api.py` (auth_order) | **fixed** (`BodySizeLimit`, 2 MiB). After: 19.5 and 78 MB → 413 after 2.3 MB heap and 0.01 s CPU. Parsing still precedes auth below the limit (at most ~10 MB heap per request) | **confirmed**: 17.8 MB body, wrong key → 401 after 92.3 MB heap (91.5 MB with a declared length); right key → 413 after 182.6 MB; after the fix 413 after 0 to 3.2 MB. No real server run |
| SEC-02 | MEDIUM | Auth fails open when `FRAUD_API_KEY` is unset or empty; no rate or concurrency limit; the shipped container is open on 0.0.0.0 | Auth matrix: key unset or `""` → `/predict` 200, `/predict/batch` 200, `/monitor` reachable. `require_api_key` returns when `expected` is falsy (`api.py:92-95` old). Dockerfile and `make docker` set no key | `probe_api.py` (auth) | **partly fixed**: `FRAUD_REQUIRE_API_KEY=1` → 503 until a key is set, on by default in the image. Rate limiting is still open. The run command `make docker` printed then got 503 on scoring unless `-e FRAUD_API_KEY` was added (Makefile not owned); since `69eb23a` (merged in `c2aac5a`, 26 December 2026) the printed command publishes the port on 127.0.0.1 only and passes `-e FRAUD_API_KEY=<secret>` | **confirmed** (the test fails on the original `api.py` and when only this fix is reverted) |
| SEC-03 | MEDIUM | One row changes other rows' history features and decisions (+inf accepted; `step` unbounded; int64 key overflow and a global running sum in `sequence.add_history`) | 5 × 500-row batches: `step=2**62-2` → new-destination share 0.956 → 0.009, decisions changed 464-473 per batch (2,343 of 2,500, all legit → review); `step=2**63-3` → 2,346 changed, counts as low as -491; `amount=1e400` → all 500 rows NaN history amounts, 5 of 2,500 changed (3 to legit); control row → 0. **Batch-size dependent:** `step=2**62-2` moved 28% / 78% / 94% / 98% of decisions at 100 / 300 / 500 / 999 rows (5 batches each). Within the bounds, a 1e15 row still moved other accounts' prior amounts by rounding (up to 0.12 with one such row, 58 with 500; no decision changed in 21 API batches). `sequence.py:30-44`, `api.py:49-57` (old) | `batch_contamination.py --trials 5 --batch 500`; `at_commit.sh c23c827 batch_contamination.py --batch N`; `residual_check.py` | **fixed at the API** (finite, ≤1e15, `step` ≤1e9). Root causes **fixed on the sprint branch**: per-account sums (`eb8430f`), rank-based key and `schema.validate` refusing inf (`e058de3`). At the corrected head (`75a61ee`) 1, 50 or 500 rows of 1e15 move nothing of the other rows (27 configurations) | **confirmed**, at a smaller share: 233, 229 and 229 of 300 decisions (about 77%) on 3 other batches. Rounding residual: **partially confirmed** (the verifier's own finding: up to 0.17 / 10.2 / 71.5 with 1 / 50 / 500 rows of 1e15; 0 decisions changed in its 3 API batches with one such row) |
| SEC-04 | LOW | Rejected inputs answered 500 instead of 422/200 | NaN in any money field or `step=Infinity` → the 422 handler cannot serialise NaN → 500 (`responses.py` render). `step ≥ 2**63-1` → OverflowError at `sequence.py:33`. `[]` → KeyError at `features.py:13`. 9 of 38 probe cases → 500 | `probe_api.py` (inputs) | **fixed** (JSON-safe 422 handler; bounds; `[]` → 200 `[]`) | **confirmed** (tests fail on the original and under each revert) |
| SEC-05 | MEDIUM | `/monitor` reads the whole, never-rotated log; one truncated line → 500; non-finite values written as `Infinity` | 888 B per row; 100,000-row log: `last=10` → 183 MB heap, `last=100000` → 562 MB, 11.5 s CPU (single runs on a loaded machine). Truncated line → 500 JSONDecodeError. An `Infinity` token was logged (`api.py:229`, old) | `dos_cost.py monitor --log-rows 100000 --last 10\|100000`; `probe_api.py` (monitor_poison) | **fixed** (tail read, malformed lines skipped and counted). After: `last=10` → 0.18 MB heap; a truncated line → 200. `last=100000` still costs 512 MB and 8.5 to 10.2 s CPU (3 runs). Rotation, retention and a smaller maximum window: proposals | **confirmed** by code review and a 300-file fuzz of the tail reader (0 mismatches); heap and CPU not rerun |
| SEC-06 | MEDIUM | Model pickles loaded without an integrity check; `ensemble.joblib` can be dropped in; container ran as root with a writable model | The tampered `best.joblib` ran its payload, `/predict` 200, fingerprint and estimator hash unchanged (rerun on the corrected code: same, without a pin). The old API ignored a pin. `api.py:98-103, 136-139` (old); `Dockerfile` (no `USER`) | `pickle_load_demo.py` | **fixed, opt-in** (`FRAUD_MODEL_SHA256`, `FRAUD_ENSEMBLE_SHA256`; non-root image). A non-ASCII pin is now refused with 503 (was 500) and a skipped ensemble is logged. The release gate still unpickles the challengers it vets | **partially confirmed**: code review and reverts (tests fail); the payload demo was not rerun by the verifier |
| SEC-07 | MEDIUM | `model_fingerprint` depends on load order and ignores the decision rule | First load `d26f74f8446a19e3`; second and later loads `14d996807a2b53a1`; two fresh subprocesses `d26f74f8446a19e3`. Threshold, review band, calibrator and OOD removed → same fingerprint. `joblib.hash` stable. `lineage.py:41-45` when reviewed (`model_fingerprint`, now lines 42-52) | `fingerprint_stability.py` | **fixed at integration** (25 December 2026: `lineage.model_fingerprint` returns `decision_fingerprint`, which the API serves in `/version` and `X-Model-Fingerprint`; the 2 strict xfail tests are ordinary tests; see the integration note at the end of SEC-07). `lineage.estimator_fingerprint` and `decision_fingerprint` come from the reproducibility audit | **confirmed** exactly (same two fingerprints; unchanged when the decision rule changes) |
| SEC-08 | LOW | Request-id check uses `match` with `$`, so `"id\n"` passes; caller-chosen ids are not unique | `request_id_for("case-1\n") == "case-1\n"`. Not reachable over HTTP/1.1, where h11 never delivers a newline in a header value. Two different transactions were logged under one id | `probe_api.py` (request_id) | **fixed** (`fullmatch`). Server-side unique id: proposal | **confirmed** |
| SEC-09 | LOW | Unauthenticated disclosure: threshold, review band, attachments, auth status, fingerprint, `promoted_from` path; `X-Model-Fingerprint` on 401s; `/docs` and `/openapi.json` (env var names, log path) | `probe_api.py` (disclosure) | same | **open** (`test_api.py` relies on an open `/health`); proposal | not checked |
| SEC-10 | MEDIUM | CPU amplification without rate limits | A 208 KB, 1000-row batch costs 0.32 s CPU, or 0.86 s with SHAP reasons (`explain=true`) in the first run; 0.41 / 0.97 s in the after run; 0.22-0.27 / 0.67-0.78 s in 5 later reruns, machine load not recorded (2 OpenMP threads, the sprint wrapper's setting). Roughly 8 to 12 explained batches per second fill 8 cores. The severity rests on there being no rate or concurrency limit at all; the cost is an order of magnitude | `dos_cost.py explain --rows 1000` | **open**; proposal (cap explain batch size, `--limit-concurrency`, proxy rate limit) | not checked; flagged the timings as single measurements on a loaded machine |
| SEC-11 | MEDIUM | Image and CI ignore `uv.lock`; uv unpinned; base image tag-pinned; floors admit vulnerable versions | Dockerfile `uv pip install -e ".[serve]"` and CI `uv pip install -e ".[dev,serve,llm]"` do not read the lock, and there are no hashes. `pip install uv` was unpinned. `fastapi>=0.115` permits Starlette < 1.0.1 (CVE-2026-48710). The shared venv differs from the lock (numpy 2.4.6 vs 2.5.5, shap 0.51.0 vs 0.54.1, xgboost 3.2.0 vs 3.4.1) | `lock_closure.py`; reading | **partly fixed** (uv pinned to 0.13.8); lock-based install is a proposal | not checked (installed fastapi 0.165.0, starlette 1.10.0, uvicorn 0.54.0 confirmed) |
| SEC-12 | LOW | CI token permissions default; actions pinned by tag | No `permissions:` block; `actions/checkout@v4`, `astral-sh/setup-uv@v5` (third party), `actions/upload-artifact@v4`; no secrets used; `pull_request`, not `pull_request_target` | reading | **partly fixed** (`permissions: contents: read`, `persist-credentials: false`). SHA pinning is a proposal. CI not run | not run; read: `contents: read` covers checkout and upload-artifact |
| SEC-13 | NOT AN ISSUE (LOW gaps) | Secrets in the tree or history | 0 high-signal and 0 generic hits in 96 commits on all branches (4.7 MB of history) and 179 files. The scanner's self-test found 6 of 6 planted fakes. `.gitignore` covers `.env` and `kaggle.json` but not `.env.*`, `*.pem`, `id_rsa`, `credentials.json` or `.netrc` | `secret_scan.py` | `.dockerignore` now excludes them and `.claude/`; `.gitignore` was a proposal (not owned), done since `69eb23a` (merged in `c2aac5a`, 26 December 2026) | not checked |
| SEC-14 | NOT AN ISSUE | Concurrent writers corrupt request-log lines (hypothesis) | 5 trials × 8 threads × 2,000 rows and 3 × 4 concurrent 1000-row requests: 0 unparseable lines, 0 lost. CPython flushes whole `write()` calls (raw writes of 8,880 bytes = 10 lines) and each `_log` write is one line | `log_interleave.py`; `probe_api.py` | refuted | not checked |
| SEC-15 | NOT AN ISSUE | CORS, CSRF, downloads, site | No CORS headers; preflight 405; `text/plain`, form and missing content-type posts → 422 (not parsed as JSON). Benchmark downloads: HTTPS, sha256 lock, parquet/CSV only. Site: mistune `escape=True` | `probe_api.py` (cors); reading | fine | not checked |
| SEC-16 | INFO | Known advisories against locked versions | None found for the serving closure or the dev extras (section 7); medium confidence | section 7 | none | not checked |

All findings are new relative to `docs/audit_findings.json` except where section 5 says otherwise (AUD-06
re-checked, AUD-21 confirmed).

## 4. Details

### SEC-01: memory exhaustion before authentication

FastAPI 0.165 (`fastapi/routing.py`, `get_request_handler`) runs `await request.body()` and `await request.json()`
before `solve_dependencies`, which is where `require_api_key` raises 401. The probe shows the order directly: with
a key configured and a wrong key sent, malformed JSON comes back 422 (parsed first), while a valid but wrong body
comes back 401 (authenticated before validation). Nothing upstream limits the body. Uvicorn 0.54's options include
`--limit-concurrency`, `--limit-max-requests` and `--h11-max-incomplete-event-size` (headers), but no body size.
The installed FastAPI offers `FastAPI(max_body_size=...)`, but the app did not set it, and the project's floor
`fastapi>=0.115` predates it.

| Body | Key | Status | Peak heap | CPU |
|---|---|---|---|---|
| 1.95 KB (10 rows) | wrong | 401 | 0.07 MB | 0.005 s |
| 1.95 MB (10,000 rows) | wrong | 401 | 9.7 MB | 0.03 s |
| 19.5 MB (100,000 rows) | wrong | 401 | 96.6 MB | 0.32 s |
| 78.0 MB (400,000 rows) | wrong | 401 | 386.5 MB | 1.35 s |
| 19.5 MB (100,000 rows) | right | 413 | 186.0 MB | 0.83 s |

Independent verification, with its own ASGI driver and a streamed 17.8 MB, 100,000-row body: a wrong key got 401
after 92.3 MB of peak heap and 1.47 s of CPU without a `Content-Length` header and after 91.5 MB with one (about 5.2
heap bytes per body byte, against my 4.96); the right key got 413 after 182.6 MB (mine: 186.0 MB for 19.5 MB). With
the fix: 413 after 3.2 MB (streamed), 0.0 MB (declared length) and 2.5 MB (right key). It also confirmed that the
installed FastAPI 0.165 re-raises `HTTPException` from the body read (`fastapi/routing.py:505`), so the streamed
cut-off reaches the exception middleware as described below, and that FastAPI ships a body-limit helper
(`fastapi/_body_limit.py`).

Extrapolating the linear trend (measured only up to 78 MB and only at the ASGI level, so this is an estimate, not an
observation): on an 8 GB host, a single 1.6 GB upload, or a handful of concurrent 300 MB ones, would need more heap
than the machine has. Neither I nor the verifier ran uvicorn or any real HTTP server, so whether a server falls over
before, at or after that point (h11 buffering, the process's other memory, the operating system's response) was not
measured; a reverse proxy with a body limit in front of it would prevent it either way. The "max 1000 transactions"
check (`predict_batch`) bounds scoring work, not parsing.

Fix (`api.py`, `BodySizeLimit`): a pure-ASGI middleware ahead of routing. A declared `Content-Length` over the limit
gets 413 at once (400 if the header is not a number). A body without one is counted as it streams, and the read
raises `HTTPException(413)` as soon as it passes the limit. FastAPI re-raises `HTTPException` from the body read, so
the client gets a normal JSON 413. The default is 2 MiB, set by `FRAUD_MAX_BODY_BYTES`; a 1000-row batch is about
0.21 MB. The middleware works on any FastAPI version. Tests: `test_oversized_body_is_refused_before_parsing_or_auth`
(3 MB of junk with a wrong key: 413, previously 422), `test_streamed_body_is_cut_off_at_the_limit` (2 of 40 chunks
read), and `test_a_full_1000_row_batch_still_fits_under_the_limit`.

### SEC-02: authentication fails open

`require_api_key` checks only `if expected and ...`, so an unset or empty `FRAUD_API_KEY` disables auth for
`/predict`, `/predict/batch` and `/monitor`. The README calls this "optional API-key auth". The deployable artifact,
the Docker image, runs `uvicorn --host 0.0.0.0` with no key, and `make docker` suggested (until `69eb23a`)
`docker run -p 8000:8000 fraud-api`, which publishes the port on every host interface. Every caller then gets
`fraud_probability`, `calibrated_probability`, `ensemble_std`, `ood_score` and, on request, SHAP reasons. That is
the oracle the threat model's evasion section assumes the attacker has ("Can probe the API"), and the one the
counterfactual search in `counterfactual.py` uses with white-box access. With exact scores and per-feature reasons,
that search needs no model file. No rate limit or concurrency limit exists anywhere (SEC-10). Authorisation is a
single shared key for scoring and monitoring alike, with no scopes. Rotating it means restarting the process with
a new environment, and there is no window in which an old and a new key both work.

Fix (opt-in, backward compatible): with `FRAUD_REQUIRE_API_KEY=1` and no key, the three protected routes answer 503
"this server requires an API key and none is configured". `/health` reports `auth_required`. The Dockerfile sets
`FRAUD_REQUIRE_API_KEY=1`, so the image fails closed. **Behaviour change:** `docker run` without
`-e FRAUD_API_KEY=...` now scores nothing; `-e FRAUD_REQUIRE_API_KEY=0` restores the old behaviour. That included the
command `make docker` printed after building until `69eb23a`, `docker run -p 8000:8000 fraud-api`: it started a
container that answers 503 on `/predict`, `/predict/batch` and `/monitor`. The image's `HEALTHCHECK` calls `/health`,
which never needs the key, so such a container reports itself healthy while refusing to score (`/health` does say
`"auth": false, "auth_required": true`). The Makefile is not this review's file, so this review left its hint
unchanged; the working command is in the Dockerfile's header comment
(`-p 127.0.0.1:8000:8000 -e FRAUD_API_KEY=<secret>`), and the Makefile change was handed to its owner (section 10).
Since `69eb23a` (merged in `c2aac5a`, 26 December 2026) `make docker` prints that command,
`docker run -p 127.0.0.1:8000:8000 -e FRAUD_API_KEY=<secret> fraud-api`; a container started without a key still
reports itself healthy. The independent verification found this by reading; the image was never built. Local
`make serve` and the tests are unchanged. Tests:
`test_require_api_key_fails_closed_without_a_key` and `test_without_the_switch_the_api_stays_open_as_documented`.

### SEC-03: one row rewrites its neighbours

`sequence.add_history` builds `key = codes * (int(step.max()) + 2) + step` in int64, sorts it, and reads history off
one cumulative sum of amounts over all accounts. Nothing in the API bounded either input:

- **`step` unbounded.** With `step = 2**62 - 2` (so `max step + 2 = 2**62`), `code * 2**62 mod 2**64` takes four
  values, so every fourth account shares a key base and each counts the others' earlier rows as its own history.
  With `step = 2**63 - 3` (`max step + 2 = 2**63 - 1`), accounts of the same parity have key bases 2 apart, and
  counts go negative (minimum -477 to -491 over the 5 seeds). A merely huge step (`10**17`) wraps harmlessly: no two
  accounts' key ranges meet. Larger values (`2**63 - 1`, `10**30`) raised OverflowError, giving 500s.
- **`+inf` accepted.** pydantic's `ge=0` admits `inf`, and Python's JSON parser turns `1e400` (valid JSON syntax) or
  `Infinity` into it. One infinite amount makes `cum[before_now] - cum[group_start]` equal to `inf - inf = NaN` for
  every account sorted after it. HGB treats NaN as missing, and the OOD range check compares NaN as in range.

Measured on 5 random 500-row test batches (seeds 0-4), paired against the same batch without the extra row:

| Extra row (fresh accounts) | Rows whose history counts changed (mean) | New-destination share | Decisions changed (5 batches) | Decision mix after (legit / review / fraud) |
|---|---|---|---|---|
| none (clean) | - | 0.956 | - | 2473 / 27 / 0 |
| control (ordinary values) | 0.0 | 0.956 | 0 | 2473 / 27 / 0 |
| `amount=1e400` | 0.0 (all 500 rows: NaN prior amounts) | 0.956 | 5 (3 to legit, 2 from legit) | 2474 / 26 / 0 |
| `amount=1e308` | 0.0 (22.2 rows: prior amounts swamped) | 0.956 | 0 | 2473 / 27 / 0 |
| `step=10**17` | 0.0 | 0.956 | 0 | 2473 / 27 / 0 |
| `step=2**62-2` | 497.8 | 0.009 | 2,343 (all legit → review) | 130 / 2370 / 0 |
| `step=2**63-3` | 495.6 | 0.011 | 2,346 (all legit → review) | 127 / 2373 / 0 |

**How many decisions move depends on the batch size.** The table above is one batch size, and its 94.8% is not a
general rate. The independent verification drew 3 other random 300-row batches (generator seed 123) and saw 233, 229
and 229 of 300 decisions change (about 77%), all `legit` → `review`, with the control row and an `amount=1e15` row
changing none. Rerunning the same script on the original code at other sizes (`at_commit.sh c23c827
batch_contamination.py --trials 5 --batch N`; the 500-row rerun reproduces the table above exactly, batch for batch):

| Batch rows | `step=2**62-2`: decisions moved (5 batches) | per batch | review share, clean → with the row | new-destination share after | `step=2**63-3`: moved | `amount=1e400`: moved |
|---|---|---|---|---|---|---|
| 100 | 141 of 500 (28%) | 22-37 | 1.0% → 29.2% | 0.042 | 259 (52%) | 0 |
| 300 | 1,167 of 1,500 (78%) | 229-238 | 1.1% → 78.9% | 0.015 | 1,329 (89%) | 2 (1 each way) |
| 500 | 2,343 of 2,500 (94%) | 464-473 | 1.1% → 94.8% | 0.009 | 2,346 (94%) | 5 (2 from legit, 3 to legit) |
| 999 | 4,886 of 4,995 (98%) | 975-979 | 1.4% → 99.2% | 0.005 | 4,789 (96%) | 5 (1 from legit, 4 to legit) |

Every decision `step=2**62-2` moved went to `review` (at 999 rows, 2 of them from `fraud`). So did every decision
`step=2**63-3` moved but one: at 999 rows a single row went from `review` to `legit`. The control row and
`step=10**17` moved nothing at any size. At every size almost no row still looks like a new destination, so the
growth with size is not explained by that share; I did not measure which history features carry it.

Reading: in this synthetic data, repeat destinations (mules) are the fraud signal. Making every destination look
established pushes calibrated scores into the review band [0.0091, 0.9), so one row floods the review queue: a
denial of service against the analysts and a hold on the customers in that batch, from 28% of the batch at 100 rows
to 98% at 999. The infinite-amount case is small (0 to 5 decisions in 5 batches), but
it moves decisions in both directions. Who can do it: anyone who can put a row into a batch, whether an API client
(anyone at all, when auth is off) or an upstream feed that passes malformed values. A real ledger would not produce
`step = 4.6e18`, so the accidental route is unlikely. The deliberate route needs control of `step`, which the API
takes from the caller. Strength: the mechanism is deterministic. The decision counts are convincing for this model,
this data and each batch size, and directionally suggestive elsewhere; they depend on what the model learned from
history features.

Fix in `api.py`: money fields `ge=0, le=1e15, allow_inf_nan=False`, and `step` `ge=0, le=10**9` (about 114,000
years of hours). These keep every engineered feature finite and keep `1000 * (1e9 + 2)` far below `2**63`. The
values the API now accepts are pinned by `test_largest_accepted_values_still_score`. The extreme values are refused
with 422 (`test_non_finite_and_out_of_range_numbers_are_refused`, 8 cases, and
`test_an_extreme_row_cannot_ride_along_in_a_batch`).

**The bounds did not keep rows apart (independent verification; since fixed in `sequence.py`).** My `api.py` comment
and the fix commit's message said the bounds meant one row could no longer rewrite the history features of the rest
of its batch. They prevent overflow and NaN, but while every prior amount was a difference of two entries of one
running sum over all accounts, an accepted 1e15 still shifted other accounts' prior amounts by floating-point
cancellation. The verifier measured errors up to 0.17 with one such row in front of 999 synthetic rows (672 rows
changed), 10.2 with 50 and 71.5 with 500; counts were unchanged, and no decision changed in its three API batches
with one such row. `residual_check.py` on the original code agrees on test batches. Of the 349 rows with a nonzero
prior amount (3 seeds × batches of 300, 500 and 999 rows), 334 moved with one row of 1e15 in front and all 349 with
50 or 500, by up to 0.12, 7.2 and 58; no count and no decision changed (21 API batches). Only `sequence.py` could
remove this, and it now does: since `eb8430f` the prior amount is a running sum within each account. At the corrected
head (`75a61ee`) the same check finds no change at all, bit for bit, in 27 configurations (3 seeds × batches of 300,
500 and 999 rows × 1, 50 or 500 rows of 1e15), and
`test_the_largest_accepted_amount_does_not_move_other_rows_in_a_batch` pins it at the API: it fails when the old
`sequence.py` is put back. The `api.py` comment now says all this.

**Root causes, outside my files, since fixed on the sprint branch.** `sequence.add_history` sorts on the account code
and the step's dense rank instead of the raw step, so no step value can wrap the key (`e058de3`), and sums within
each account (`eb8430f`); `schema.validate` reports infinite money values as errors (`e058de3`), which `fraud-predict`
enforces through `validate_or_raise` (`fraud-monitor`'s CSV path does not call the schema check; with per-account
sums an infinite amount stays in its own account's history either way). The three strict expected failures this
review wrote for them are ordinary regression tests now (`test_history_of_unrelated_accounts_survives_a_huge_step`,
`test_history_amounts_of_other_accounts_stay_finite`, `test_schema_rejects_infinite_amounts`).

### SEC-04: 500s on inputs that should be refused

The default FastAPI 422 handler echoes each offending `input`. When that input is NaN or inf, `JSONResponse`
(`allow_nan=False`) raises, and the caller gets 500 for an input the schema had correctly rejected. There were three
more 500s: `step ≥ 2**63-1` (OverflowError in `sequence.py`), `step = 10**30`, and an empty batch (KeyError in
`features.engineer`). These are not persistent, because no row is logged, but they are free for any caller and
produce server-side tracebacks. The 500 body is Starlette's plain "Internal Server Error", with no trace or path in
the response. The 503 details name make targets ("run make train && make evaluate"), which is harmless.

Fix: a JSON-safe validation handler (non-finite echoes become `"nan"`/`"inf"`), the bounds above, and `[]` returns
`[]`. Tests: `test_nan_input_is_a_422_not_a_500` (3 fields) and `test_empty_batch_is_an_empty_answer_not_a_500`.
The independent verification confirmed that each fails when only its own fix is reverted.

### SEC-05: the request log and /monitor

- Growth: 888.5 bytes per scored row, with no rotation or retention. A 1000-row request (0.21 MB in) appends about
  0.89 MB, about 4x the bytes received. When auth is off, anyone can fill the disk at that rate.
- Cost: `/monitor` did `path.read_text().splitlines()[-last:]`, so its memory followed the whole file, not the
  window. On a 100,000-row (88.8 MB) log, `last=10` peaked at 183 MB of heap and `last=100000` at 562 MB, with 11.5 s
  of CPU (23.5 s wall on the loaded machine; one run). `/monitor` runs in the scoring process, so a large log can
  take the scorer down with it.
- Robustness: a line cut short (a crash or a full disk mid-write) merges with the next line, `json.loads` raises,
  and `/monitor` answers 500 for as long as that line is inside the window, which can be up to 100,000 rows.
- Strict JSON: non-finite features were written as `Infinity`, which RFC 8259 parsers (`jq`, browsers, most log
  pipelines) reject. After the SEC-03 fix the API can no longer produce them.
- Privacy (confirms AUD-21): rows hold exact amounts, balances and `step`; account identifiers are not among the
  logged features, but a caller's `X-Request-ID` is logged verbatim and can carry one (P-13 in
  `docs/privacy_deep_audit.md`; SEC-08). The file is created with the process umask (0644 here), so any local user
  can read it.

Fix: `_tail_lines` reads backwards in 64 KiB blocks until it has `last + 1` newlines, so memory follows the window.
`_parse_log` skips and counts lines that are not valid JSON objects with `features` and `decision`. `MonitorStatus`
gains `malformed_lines`, an additive change. Tests: `test_monitor_skips_a_line_cut_short_by_a_crash` (500 before;
now 200, n = 49, one malformed line), `test_monitor_memory_follows_the_window_not_the_log` (peak heap under a
quarter of an 18 MB log for `last=10`), and `test_monitor_window_is_the_last_rows`. Rotation, retention and file
permissions remain proposals. The independent verification compared `_tail_lines` with a naive
`splitlines()[-n:]` on 300 random files (random block sizes, windows and trailing newlines): 0 mismatches; restoring
the old read makes both regression tests fail. It did not rerun the heap and CPU figures. The largest window on the
fixed code cost 511.7 MB and 10.2 s of CPU in the after run, and 511.6 MB with 8.7 and 8.5 s of CPU in two reruns at
the corrected head (machine load not recorded): the heap is stable, the CPU time is a range.

### SEC-06: model loading executes the file

`joblib.load` is pickle, and pickle runs code. No model path comes from request input: every `joblib.load` in
`src/` uses `config.MODELS_DIR` or a CLI argument. The risk is therefore who can write `models/`. That includes the
API process itself, which ran as root in the image with a root-owned, writable model, and anyone with access to a
mounted model volume. Before the fix: the payload ran on the first request, `/predict` kept answering 200, and both
the served fingerprint (`14d996807a2b53a1`) and `joblib.hash` of the estimator matched the genuine model, because
the payload ran and then returned the genuine bundle. No check on the loaded object can catch this; only a digest of
the file taken before unpickling can. `ensemble.joblib` is loaded whenever it exists, so dropping one in is enough.
`release.promote` and `fraud-release` also `joblib.load` the challenger they are about to vet, so vetting a model
from an untrusted source runs it in the operator's shell.

Fix (opt-in): `_load_pickle` reads the file once, compares its SHA-256 with `FRAUD_MODEL_SHA256` (case-insensitive,
constant-time) and unpickles the same bytes, so there is no check-then-load race. `get_ensemble` refuses an unpinned
ensemble when the model is pinned, and skips a mismatching one. The image runs as uid 10001; code and model are
root-owned and read-only to it, and only `/app/runs` is writable. Tests:
`test_model_pin_refuses_a_tampered_file_before_it_runs` (payload did not run, 503),
`test_model_pin_accepts_the_genuine_file`,
`test_unpinned_ensemble_is_not_loaded_next_to_a_pinned_model` and `test_pinned_ensemble_is_loaded`. Residual risk: pins
are off by default, the release gate still unpickles challengers, and pickles remain the format. skops or ONNX for
the estimator would remove the class of problem; that is a proposal.

Independent verification: **partially confirmed.** It read `_load_pickle` (it hashes the same bytes it unpickles, so
there is no check-then-load race) and `get_ensemble`, and both regression tests failed when it reverted the pin check
or the ensemble skip. It did not run `pickle_load_demo.py`, so it accepted "the payload ran before the fix" from the
code (`joblib.load` is pickle) rather than reproducing it. The correction pass reran the demo on the corrected code
(`verification/pickle_load_demo_head.json`): with no pin, which is still the default, the payload ran, `/health` and
`/predict` answered 200, and the served fingerprint (`14d996807a2b53a1`) and the estimator's `joblib.hash` were those
of the genuine model; pinned to the genuine digest, the tampered file got 503 and the payload did not run. The
verifier also found two defects in the fix, both corrected: a pin containing a non-ASCII character made
`hmac.compare_digest` raise `TypeError`, so every request answered 500 instead of the file being refused (the digests
are now compared as bytes; `test_a_non_ascii_pin_is_refused_not_a_500`), and an ensemble skipped for a missing or
mismatching pin left no trace beyond `"ensemble": false` on `/health` (a warning is now logged;
`test_a_skipped_ensemble_is_logged`). Each of the two tests fails when only its fix is reverted.

### SEC-07: the fingerprint is neither stable nor complete

`lineage.model_fingerprint` hashes `pickle.dumps(bundle["model"], protocol=5)` plus the columns, and pickle memoises
by object identity. What I verified with `pickletools.dis` on two loads of the baseline file: after the first load,
the re-pickle writes the estimator's `scoring` value `'loss'` as a back-reference to the `loss` attribute key
(`BINGET 5`), so the two are one object. After a second load they are two objects, and the string is written twice,
which makes the frame 23 bytes longer. Every attribute pickles identically on its own; only the sharing differs.
The likely cause, which I inferred and did not trace, is string interning during unpickling: on the first load the
file's shared string becomes the interpreter's interned `'loss'`, and on later loads the attribute key is replaced
by that interned object while the value stays a fresh copy. Consequences:

- One file has two fingerprints: `d26f74f8446a19e3` (first load, and in fresh processes) and `14d996807a2b53a1`
  (second and later loads). `models/lineage.json` in the baseline records `d26f74f8446a19e3`. The API serves
  `14d996807a2b53a1` whenever the bundle was loaded more than once in its process, for example after
  `get_bundle.cache_clear()` or in the test suite. The committed docs quote `32dbb8fc4dbd2364` for a model with the
  same test metrics. I could not tell whether that was a different estimator; the reproducibility audit has since
  traced it to the training machine's thread count (REP-03 in `docs/reproducibility_audit.md`: the fitted booster
  stores `n_threads`, 8 there against 2 here, and the predictions are bit-identical), so the legacy fingerprint
  also changes with where a model was trained.
- The fingerprint covers neither the threshold, the review band, the calibrator, the OOD detector nor the conformal
  quantiles. Changing all of them leaves it unchanged, yet those are what turn a score into `legit` / `review` /
  `fraud`. "`/version` and `X-Model-Fingerprint` tie every decision to a model" (THREAT_MODEL) holds for the
  estimator at best, and not for the decision.

`joblib.hash(bundle["model"])` gave `717e60b3ac65d891` on every load and in a fresh process, because joblib's hasher
does not memoise strings. (That holds for this booster, not for forests: one random forest file gave 4 `joblib.hash`
values in 4 fresh processes, because padding bytes in its tree nodes differ per process; REP-04 in
`docs/reproducibility_audit.md`, which says the fix suggested here would not have worked for the OOD detector's
isolation forest either. The content fingerprints `lineage.py` now has read the node arrays field by field instead.)
Suggested fix in `lineage.py`: hash `joblib.hash` of the estimator together with the decision parameters, and keep
the file SHA-256 separately as the integrity value (SEC-06). Pinned by
`test_fingerprint_is_the_same_for_every_load_of_a_file` (runs in a fresh subprocess) and
`test_fingerprint_changes_when_the_decision_rule_changes`.

Independent verification: **confirmed exactly.** Three loads of `models/best.joblib` in one process gave
`d26f74f8446a19e3`, `14d996807a2b53a1`, `14d996807a2b53a1`, and changing the threshold and review band and removing
the calibrator and OOD detector left the fingerprint unchanged (`lineage.py:41-45` hashes only `pickle.dumps(model)`
and the columns). Since the review, the reproducibility audit has added `lineage.estimator_fingerprint` and
`lineage.decision_fingerprint`, content hashes that gave the same value for every load of a file in that audit's
checks (one machine, one set of library versions) and, for the second, cover the decision parameters (`threshold`,
`cost_threshold`, `review_band`, `calibrator`, `conformal`, `ood`), plus `lineage.file_sha256`, the value
`FRAUD_MODEL_SHA256` pins. The API still serves the legacy `model_fingerprint` in `/version` and
`X-Model-Fingerprint`, so SEC-07 stays open for the API and both strict expected failures still hold.

Integration note (orchestrator, 25 December 2026): `lineage.model_fingerprint` now returns `lineage.decision_fingerprint`, so
`/version`, `X-Model-Fingerprint`, the dashboard and the generated documents serve the content-based decision
identifier, and both strict expected failures above are ordinary tests that pass (a targeted revert makes them fail
again). The pickle hash measured here is kept as `lineage.pickle_fingerprint`;
`scripts/sprint/a13-security/fingerprint_stability.py` uses it, so it still reproduces the values above. `/version`
does not report `file_sha256` yet (next step 2).

### SEC-08 to SEC-12, briefly

- **SEC-08.** `re.match(r"^[A-Za-z0-9._-]{1,64}$", "id\n")` matches, because `$` also matches before a trailing
  newline. Over HTTP/1.1 the newline cannot arrive (h11 splits header lines on it), so this is defence in depth. I
  fixed it with `fullmatch` (`test_request_id_with_a_trailing_newline_is_replaced`). Separately, the API echoes
  caller-chosen ids verbatim, so two different transactions were logged under `case-4711`; a dispute lookup by id
  can return someone else's row. Proposal: also log a server-generated id.
- **SEC-09.** Unauthenticated callers see the threshold (0.6053428547829771), the review band, the attachments, auth
  status, the fingerprint, and `promoted_from`, which is the challenger path as typed and can be absolute. 401
  responses also carry `X-Model-Fingerprint`. `/docs` loads `swagger-ui-dist@5` from cdn.jsdelivr.net into the
  API's own origin, at a floating major version and without subresource integrity (`fastapi/openapi/docs.py`). The
  OpenAPI description (the module docstring) names the environment variables and `runs/requests.jsonl`. None of
  this is secret on its own, but together it calibrates an attacker who also has scores. I left `/health` as it is
  because `tests/test_api.py` asserts `auth` there without a key. Proposal: a minimal unauthenticated `/health`,
  `/version` behind the key when one is set, and `docs_url=None` in production. Streamlit binds to every interface
  when `server.address` is unset, which is the default, so `make demo` exposes an unauthenticated scoring page to
  the local network.
- **SEC-10.** A 1000-row explained batch cost 0.86 s of CPU (0.32 s without SHAP) in the first run and 0.97 s
  (0.41 s) in the after run, both single timings at load average 27 to 49; five reruns at the corrected head (machine
  load not recorded) gave 0.67 to 0.78 s (0.22 to 0.27 s). All with 2 OpenMP threads per process, the sprint
  wrapper's setting. At 0.67 to 0.97 s per call, roughly 8 to 12 explained batches per second fill this 8-core
  machine, and `/monitor?last=100000` costs 8.5 to 11.5 s of CPU per call (four runs, two versions of the code; each
  run timed one call, as process CPU time with `tracemalloc` running). The performance audit's warm, untraced timings
  of up to 20,000 rows extrapolate to about 1.5 s of wall time for that window (PERF-10 in
  `docs/performance_audit.md`); the two were measured differently, and the gap between them is not explained. These
  are orders of magnitude, not capacity figures (strength: directionally suggestive). The MEDIUM rating rests on
  there being no rate or concurrency limit anywhere and on a caller being able to buy about a CPU-second per request,
  not on the exact rate. Proposals: allow `explain=true` only for small batches (e.g. ≤ 50 rows), run uvicorn with
  `--limit-concurrency`, and rate-limit per key at a proxy.
- **SEC-11.** The image and CI install with `uv pip install`, which resolves fresh from the `>=` floors in
  `pyproject.toml` and verifies no hashes. The lock (170 packages, refreshed 2026-11-26) is used by nobody except an
  implicit `uv run` sync of the base dependencies in CI. That behaviour is documented by uv and was not verified
  here, because the sprint rules forbid running uv. What the tests run on is a shared venv that differs from the
  lock. I pinned `uv==0.13.8` in the Dockerfile, the version installed here. Proposals: `COPY uv.lock` and
  `uv sync --frozen --no-dev --extra serve` in the image and `uv sync --locked` in CI; pin the base image by digest;
  raise the `fastapi` floor to a release whose Starlette has the 2026 fixes (≥ 1.3.1).
- **SEC-12.** No `permissions:` block (now `contents: read`) and a persisted checkout token (now
  `persist-credentials: false`). Third-party actions are pinned by tag (`astral-sh/setup-uv@v5`); pin by commit SHA.
  No secrets are used, and the trigger is `pull_request`, so fork PRs get no secrets. I could not run CI from here.
- **SEC-09 to SEC-12 were not checked by the independent verification**, apart from reading: the Dockerfile and CI
  changes were neither built nor run by anyone (no Docker on this machine), `useradd` exists in `python:3.11-slim`,
  the `HEALTHCHECK` calls `/health`, which stays open under `FRAUD_REQUIRE_API_KEY=1`, and `permissions: contents:
  read` is enough for checkout and `upload-artifact`. It confirmed the installed versions (fastapi 0.165.0,
  starlette 1.10.0, uvicorn 0.54.0) and did not check the advisory list.

## 5. Claims checked

**Invalidated or overstated**

| Claim | Where | Verdict |
|---|---|---|
| "max 1000 transactions per request" bounds a request's cost | `api.py`, `/predict/batch` | Invalid: enforced after the whole body is parsed and validated (SEC-01) |
| "validated input" | SPEC.md, "Can it be served safely?" | Partly: +inf, 1e300 and unbounded `step` were accepted, and NaN gave 500 (SEC-03/04); fixed |
| "No raw score returned to end customers; API keys and rate limits are the deployer's job" | THREAT_MODEL.md | Not a property of the code: the API returns raw scores and reasons to any caller, auth is off by default and there is no rate limiting (SEC-02/10) |
| "`/version` and `X-Model-Fingerprint` tie every decision to a model" | THREAT_MODEL.md, api.py | Overstated as reviewed: the fingerprint changed with load order (and, the reproducibility audit found, with the training machine's thread count, REP-03) and ignored the decision rule (SEC-07). Fixed at integration (25 December 2026): `model_fingerprint` returns `decision_fingerprint`, a content hash that covers the decision parameters, leaves out the thread count and gave one value per file in the reproducibility audit's checks (one machine, one set of library versions; SEC-07, its last two paragraphs) |
| "a privacy-safe request log" | README.md | Overstated: pseudonymous (AUD-21, confirmed), unbounded, world-readable by default (SEC-05) |
| Infrastructure security of the serving host is out of scope | THREAT_MODEL.md | Reasonable for the host, but the repo ships the container, and it ran as root, open, without limits (SEC-02/06) |
| With the bounds, "one row can no longer rewrite the history features of the rest of its batch" | this review: the message of fix commit `328df35`, and implied by the `api.py` comment on `MAX_MONEY` | Overstated (independent verification): the bounds stopped overflow and NaN, but until `sequence.py` summed within each account (`eb8430f`) an accepted 1e15 still moved other accounts' prior amounts by rounding (up to about 72 with 500 such rows; no decision changed in the batches checked). True at the corrected head (SEC-03) |
| One extra row: "2,343 of 2,473 legit decisions became `review` (review share 1.1% to 94.8%)", with no batch size attached | this review, first version of the summary | Overstated as a general rate: true for 500-row batches, but the share of decisions moved is 28% to 98% from 100 to 999 rows (independent verification: about 77% at 300) (SEC-03) |
| 23 of the 27 new tests fail on the original `api.py` | this review, section 8 and the test file's docstring | Overstated as a count of regressions: 21 fail on behaviour; 2 fail only because they read the new constants (section 8) |

**Survived**

| Claim | Evidence |
|---|---|
| Account identifiers are never logged (`api.py` docstring) | True for the feature payload only. Logged rows hold only engineered features: `nameOrig`/`nameDest` are dropped in `features.engineer` (`destIsMerchant` is a boolean), and `tests/test_api.py` checks it. But the caller's `X-Request-ID` is logged verbatim, so an account id used as the request id is written to every row logged under it (P-13 in `docs/privacy_deep_audit.md`, open, pinned by a strict expected failure; it extends SEC-08) |
| AUD-06 fixed: the key comparison is constant-time | `hmac.compare_digest` on both sides (`api.py:require_api_key`) |
| Out-of-distribution inputs go to review | All 20 single-row cases with an infinite or 1e39/1e300 money value came back `review` with the original code: the OOD range envelope caught them. (Batch contamination goes around it: history counts are exempt from the envelope by design, AUD-04) |
| Downloaded benchmark data is treated as untrusted | HTTPS URLs, sha256 lock verified before reading, parquet and CSV only (`benchmark/loaders.py`) |
| The results site escapes report text | `mistune.create_markdown(escape=True)`, and `html.escape` on titles (`site.py`) |

## 6. Experiments and uncertainty

| Experiment | Command (from the worktree root, `PY=.claude/sprint/py` wrapper) | Sample | Result | Uncertainty |
|---|---|---|---|---|
| API probe (before) | `$PY scripts/sprint/a13-security/probe_api.py --out experiments/results/a13-security/before/api_probe.json` | 38 input cases, 3 key modes × 7 routes | 9 of 38 → 500; 10 of 11 non-finite and 12 of 13 huge cases → 200 | Deterministic |
| Batch contamination (before) | `$PY scripts/sprint/a13-security/batch_contamination.py --trials 5 --batch 500 --out .../before/batch_contamination.json` | 5 batches × 500 test rows (seeds 0-4); about 0.65 frauds per batch at 0.13% | 2,343 / 2,500 decisions changed for `step=2**62-2`; 0 for the control | Mechanism deterministic. Counts per batch 464-473 (range over 5 seeds). One model and one synthetic dataset; no labels used, so no accuracy claim |
| Pre-auth body cost (before) | `$PY scripts/sprint/a13-security/dos_cost.py body --rows N --key wrong` | 1 request per size | heap ≈ 4.96 × body | Heap from `tracemalloc` (Python allocations only; RSS can be higher); CPU times on a loaded machine |
| `/monitor` cost (before) | `$PY scripts/sprint/a13-security/dos_cost.py monitor --log-rows 100000 --last 10` (and `--last 100000`) | 100,000 replicated log rows | 183 MB / 562 MB heap | as above |
| SHAP cost | `$PY scripts/sprint/a13-security/dos_cost.py explain --rows 1000` | 1 timed request after warm-up | 0.32 s vs 0.86 s CPU | Single measurement, loaded machine: ±50% would not surprise me (five later reruns came out 10% to 30% lower with SHAP and 16% to 45% lower without; see the last rows) |
| Pickle load | `$PY scripts/sprint/a13-security/pickle_load_demo.py` | 1 | payload ran; fingerprint unchanged | Deterministic |
| Fingerprint stability | `$PY scripts/sprint/a13-security/fingerprint_stability.py` | 2 in-process loads, 2 subprocesses | 2 distinct fingerprints for one file | Deterministic on this machine. The mechanism (string identity at unpickling) may differ across Python versions |
| Log writers | `$PY scripts/sprint/a13-security/log_interleave.py --trials 5` | 80,000 concurrent lines | 0 bad | Refutes corruption for CPython 3.11 on APFS; not proven for other filesystems or Python builds |
| Secret scan | `$PY scripts/sprint/a13-security/secret_scan.py` | 96 commits (all branches), 179 files, plus 6 planted fakes | 0 hits; 6 of 6 fakes found | Regex scanning misses unusual formats; a key pasted as a split string would not be found. Other agents' branches keep growing, so the commit count changes between runs |
| After-fix runs | the same commands with `after/` outputs, then `record_results.py --phase after` | same | section 8 | same |
| Batch contamination by batch size (correction pass, original code) | `bash scripts/sprint/a13-security/at_commit.sh c23c827 scripts/sprint/a13-security/batch_contamination.py --trials 5 --batch N --out $PWD/experiments/results/a13-security/verification/batch_contamination_c23c827_bN.json`, N = 100, 300, 500, 999 | 5 batches per size (seeds 0-4) | `step=2**62-2` moved 28% / 78% / 94% / 98% of decisions; the 500-row run equals the first run batch for batch | Same as the first run; per-batch ranges in section 4. The verifier's 77% on 3 other 300-row batches agrees with the 300-row row |
| Rounding residual (correction pass) | `at_commit.sh c23c827 .../residual_check.py --label c23c827 --out ...` and `$PY scripts/sprint/a13-security/residual_check.py --label head --out .../verification/residual_head.json` | 3 seeds × batches of 300 / 500 / 999 test rows × 1 / 50 / 500 rows of 1e15 (27 configurations; 21 fit through the API) | Original code: 334 / 349 / 349 of the 349 rows with a prior amount moved, by up to 0.12 / 7.2 / 58; 0 counts and 0 decisions changed. Corrected head: 0 changes of any kind | Exact comparison, deterministic. One dataset; the verifier's larger errors (0.17 / 10.2 / 71.5) came from 999 synthetic rows in which 672 rows' prior amounts moved, while these 999-row test batches have only 82 to 85 rows with any prior amount |
| Pickle load on the corrected code (correction pass) | `$PY scripts/sprint/a13-security/pickle_load_demo.py --out .../verification/pickle_load_demo_head.json` | 1 | unpinned: payload ran, fingerprint and estimator hash unchanged; pinned: 503, payload did not run | Deterministic |
| SHAP and `/monitor` cost on the corrected code (correction pass) | `$PY scripts/sprint/a13-security/dos_cost.py explain --rows 1000 --out .../verification/dos_cost_explain_head.jsonl` five times; `dos_cost.py monitor --log-rows 100000 --last 100000 --out .../verification/dos_cost_monitor_head.jsonl` twice (each run appends one line) | 5 and 2 runs | 0.22-0.27 / 0.67-0.78 s CPU (plain / SHAP); 8.5 and 8.7 s CPU, 511.6 MB heap for `/monitor` | Timings on a shared machine; 2 OpenMP threads per process (the sprint wrapper's setting); the files record neither the commit nor the machine load |

No experiment uses the test labels to choose anything, and no operating point was tuned. The batch experiment reads
test rows without labels and compares decisions only.

## 7. Dependencies

Locked versions (`uv.lock`, refreshed 2026-11-26) of the security-relevant packages. "Image" means the package is in
the locked closure of base plus `serve` (`lock_closure.py`). Advisory status is from my knowledge (to mid-2026) plus
targeted searches of public advisory pages on 2026-11-28. **No vulnerability database was queried**, so absence
means "none found", not "none exist".

| Package | Locked | In image | Advisories checked (fixed in) | Status |
|---|---|---|---|---|
| fastapi | 0.165.0 | yes | none against fastapi core found for 2026 | ok |
| starlette | 1.10.0 | yes | CVE-2026-48710 "BadHost" (1.0.1), CVE-2026-48817 (1.1.0), CVE-2026-48818 Windows StaticFiles (1.1.0), CVE-2026-54282 (1.3.0), CVE-2026-54283 urlencoded form DoS (1.3.1), CVE-2025-62727 (0.49.1) | not affected |
| uvicorn | 0.54.0 | yes | none found since CVE-2020-7694/7695 | ok |
| h11 | 0.16.0 | yes | CVE-2025-43859 / PYSEC-2026-348 (0.16.0) | not affected |
| pydantic / pydantic-core | 2.14.4 / 2.50.5 | yes | CVE-2024-3772 (2.4.0) | not affected |
| anyio | 4.16.0 | yes | none found | ok |
| joblib | 1.6.0 | yes | CVE-2024-34997 (disputed; pickle loading is code execution by design) | by design: see SEC-06 |
| pillow | 13.0.0 | yes (via matplotlib) | CVE-2025-48379 (11.3.0) | not affected |
| pyarrow | 26.0.1 | yes | CVE-2023-47248 (14.0.1) | not affected |
| numpy / scikit-learn | 2.5.5 / 1.9.1 | yes | CVE-2024-5206 sklearn (1.5.0) | not affected |
| jinja2 | 3.1.6 | dev only | CVE-2025-27516 (3.1.6), PYSEC-2026-1472 (3.1.5) | not affected; I did not confirm PYSEC-2026-1475's fixed version |
| urllib3 | 2.8.0 | dev only | CVE-2026-21441 (2.6.3), CVE-2026-44432 (2.7.0), GHSA-vxq7-64xx-v4gw and GHSA-gh4c-6fx4-qh6g (reported fixed in 2.8.0; not confirmed upstream) | probably not affected |
| requests | 2.34.2 | dev only | CVE-2024-47081 (2.32.4) | not affected |
| tornado | 6.6.1 | dev only (streamlit, jupyter) | CVE-2025-67725/67726 (6.5.3), CVE-2026-31958 (6.5.5), CVE-2026-49854 (6.5.6), 6.5.9 security release | not affected as far as I can tell (6.6.1 > 6.5.9) |
| streamlit | 1.67.0 | dev/demo only | CVE-2026-33682 (1.54.0), CVE-2026-10804 (1.53.1?) | not affected |
| python-multipart | 0.0.34 | dev only | CVE-2024-53981 (0.0.18); a 2026 path-traversal fix in 0.0.22 (from memory, not re-checked) | not affected |
| protobuf | 7.36.2 | dev only | CVE-2025-4565 (4.25.8 / 5.29.5 / 6.31.1) | not affected |
| setuptools | 84.2.1 | dev only | CVE-2025-47273 (78.1.1) | not affected |

Two caveats that matter more than the table. (1) The image does not install these versions; it installs whatever
resolves at build time (SEC-11). (2) The test venv on this machine is not the lock either.

## 8. After the fixes

The same scripts, run at the fix commit `328df35` (`experiments/results/a13-security/after/`, registry records
`*_after`), against the same baseline model:

| Measurement | Before (`c23c827`) | After (`328df35`) |
|---|---|---|
| Probe cases answered 500 | 9 of 38 | 0 of 38 |
| Non-finite / huge values accepted with 200 | 10 of 11 / 12 of 13 | 0 / 0 (all 422) |
| Rows with `Infinity` written to the log | 10 | 0 |
| Empty batch | 500 | 200, `[]` |
| `/monitor` after a truncated log line | 500 | 200 (`malformed_lines` 1) |
| 78 MB body, wrong key | 401 after 386.5 MB heap, 1.35 s CPU | 413 after 2.3 MB heap, 0.01 s CPU |
| 19.5 MB authorised batch | 413 after 186.0 MB heap | 413 after 2.3 MB heap |
| 1.95 MB body (under the limit), wrong key | 401 after 9.7 MB | 401 after 9.7 MB (unchanged: within the limit) |
| `/monitor?last=10`, 100,000-row log | 183.3 MB heap, 0.39 s CPU | 0.18 MB heap, 0.05 s CPU |
| `/monitor?last=100000`, same log | 562.3 MB heap, 11.5 s CPU | 511.7 MB heap, 10.2 s CPU (the window itself) |
| Batch extra row `step=2**62-2` (500-row batches) | 200; 2,343 of 2,500 decisions changed (28% to 98% of a batch at 100 to 999 rows) | 422; nothing scored |
| Batch control row | 0 changed | 0 changed (same decisions: 2473 / 27 / 0) |
| Tampered `best.joblib`, pinned | payload ran (pin ignored) | 503, payload did not run |
| Tampered `best.joblib`, not pinned | payload ran | payload ran (pinning is opt-in) |
| Request id `"case-1\n"` | kept | replaced |
| 1000-row batch CPU, plain / SHAP | 0.32 / 0.86 s | 0.41 / 0.97 s (code path unchanged; the difference is machine load) |

Unchanged on purpose: the API stays open when no key is set and `FRAUD_REQUIRE_API_KEY` is not set, so local use
and `tests/test_api.py` behave as before. `/health` and `/version` are unchanged. Small malformed bodies are still
parsed before the key check (FastAPI's order), now with at most about 10 MB of heap per request.

Full test suite with the fixes: `$PY -m pytest -q`: 131 passed, 11 xfailed (baseline 104 passed, 6 xfailed, plus 27
new tests and 5 new strict expected failures). Ruff is clean. On the original `api.py`, 23 of the 27 new tests fail,
but only **21 of them on behaviour**. The other 2, `test_a_full_1000_row_batch_still_fits_under_the_limit` and
`test_largest_accepted_values_still_score`, fail there only with `AttributeError`, because they read constants the
fix added (`DEFAULT_MAX_BODY_BYTES`, `MAX_MONEY`, `MAX_STEP`); like the 4 that pass, they are compatibility checks
(the API stays open without the switch; a genuine pinned model and a pinned ensemble load; the `/monitor` window).
The first version of this section counted all 23 as if they pinned behaviour (independent verification). The
verifier also reverted each fix on its own in a scratch copy and saw its own regression tests fail every time: body
limit 2 of 2, money and step bounds 8 of 9 (the case that still passes, `step=1e400`, is refused by pydantic's
integer type anyway), the old `/monitor` read 2 of 2, `match` with `$` 1 of 1, the JSON-safe 422 handler 3 of 3, the
empty-batch return 1 of 1, `FRAUD_REQUIRE_API_KEY` 1 of 1, the SHA-256 pin 1 of 1, the unpinned-ensemble skip 1 of 1.

The correction pass added three tests: `test_a_non_ascii_pin_is_refused_not_a_500`,
`test_a_skipped_ensemble_is_logged` and `test_the_largest_accepted_amount_does_not_move_other_rows_in_a_batch`. Each
was run on 2026-12-25 against a scratch copy of `src/` with only its own fix undone, and failed for the reason it
names: the original string comparison of the pin answered 500, not 503; without the two `log.warning` calls no
warning was recorded; with the `sequence.py` the review started from (one running sum over all accounts) the other
rows' logged features differed in their prior amounts. With that old `sequence.py`, the two
history tests that used to be strict expected failures fail again too. With the root-cause fixes on the sprint branch,
the three strict expected failures for `sequence.py` and `schema.py` are ordinary tests that pass; the two for
`lineage.py` remain, and the reproducibility audit left `model_fingerprint` unchanged so that they hold.
`tests/test_sprint_security.py` at the corrected head: 33 passed, 2 xfailed. Full suite after merging the sprint
branch on 2026-12-25 (merge `9a4f35e`): 712 passed, 4 skipped, 41 xfailed, no unexpected passes; ruff clean on `src`,
`tests` and `scripts/sprint/a13-security`.

## 9. Open uncertainties

- The real-server behaviour of SEC-01 (uvicorn plus h11 buffering, proxies in front) was reasoned from code and
  `uvicorn --help`, not measured, by me or by the independent verification. Whether the 5-bytes-per-byte cost takes
  a real host down, and at what body size or concurrency, is an extrapolation. A reverse proxy with
  `client_max_body_size` would mitigate it independently.
- SEC-03's decision effect depends on the batch size (28% to 98% of decisions from 100 to 999 rows on the original
  code) and on the model's use of history features. On real PaySim, or with the history store AUD-25 calls for, the
  size of the flip could be very different. Which history features carry the growth with batch size was not
  measured. The overflow and the NaN mechanism do not depend on the data.
- SEC-07's two-fingerprint mechanism was observed with CPython 3.11.16, numpy 2.4.6 and scikit-learn 1.9.1. It
  depends on string interning during unpickling, which other versions may handle differently. The scope gap does
  not depend on versions.
- The dependency review is not a scan. Advisories published after my searches, or for packages I did not search,
  are not covered.
- The Dockerfile changes were not built (no Docker here, for me or for the verifier). They are standard (`useradd`,
  `USER`, a pinned uv, extra `ENV` lines), but a build is the real test. `NUMBA_CACHE_DIR` and `MPLCONFIGDIR` point
  at `/tmp`, so libraries that cache to the home directory still work as the unprivileged user. The image fails
  closed, so a container started without `-e FRAUD_API_KEY` (as the run command `make docker` printed until
  `69eb23a`) answers 503 on scoring and still passes its health check (SEC-02).
- The CI changes were not run. `permissions: contents: read` is enough for checkout and `upload-artifact@v4`, which
  uses the runtime token, but nobody has seen a run.
- The first timing figures come from a machine shared with many agents (load average 27-49, swap nearly full); the
  correction pass's reruns, whose machine load was not recorded, came out 10% to 45% lower in CPU time. Both are
  orders of magnitude.
- SEC-09 to SEC-16 and the claims in section 5 were not checked by the independent verification (section 11).

## 10. Recommended next steps (proposals; not implemented)

1. Done since the review, on the sprint branch (`eb8430f`, `e058de3`): the root cause of SEC-03 in `sequence.py` is
   fixed, `schema.validate` rejects non-finite values, and the three strict xfails are passing tests (SEC-03).
2. Serve a stable, complete identifier. `lineage.decision_fingerprint` (estimator plus decision parameters) and
   `lineage.file_sha256` now exist; the API should put the first in `/version` and `X-Model-Fingerprint` in place of
   `model_fingerprint`, report the second as the integrity value, and the two SEC-07 xfails should then be turned
   into ordinary tests. Generated documents that quote the old fingerprint would change with it. (Done at integration
   on 25 December 2026, except reporting `file_sha256` in `/version`; see the note at the end of SEC-07.)
3. Make auth fail closed everywhere (not only in the image). Support several keys for rotation. Rate-limit per key.
   Cap `explain=true` to small batches. Run uvicorn with `--limit-concurrency`.
4. Install from the lock with hash checking in the image and CI (`uv sync --frozen`/`--locked`), pin the base image
   by digest and the actions by SHA, and raise the `fastapi` floor.
5. Rotate the request log by size, keep it for a stated period, create it with mode 0600, and log a server-side
   unique id next to the caller's. Lower `/monitor`'s maximum window (100,000 rows cost about 0.5 GB and 8.5 to
   11.5 s of CPU per call) or compute it on a sample.
6. Shrink unauthenticated `/health` to status only, put `/version` behind the key when one is set, and disable
   `/docs` in production.
7. Extend `.gitignore` with `.env.*`, `*.pem`, `*.key`, `id_rsa*`, `credentials.json` and `.netrc`. (Done in
   `69eb23a`, merged in `c2aac5a` on 26 December 2026.)
8. Treat the release gate's input as untrusted: refuse a challenger whose file digest is not on an allow-list
   written by the training job, or move the estimator to a non-executable format (skops, ONNX).
9. Make the Makefile's `docker` hint match the fail-closed image (owner of the Makefile), for example
   `docker run -p 127.0.0.1:8000:8000 -e FRAUD_API_KEY=<secret> fraud-api`, and consider a health check that
   reports a server which refuses to score as unhealthy, or at least says so in `/health` (it already reports
   `auth_required` and `auth`). (The hint is done: `make docker` prints that command since `69eb23a`, merged in
   `c2aac5a` on 26 December 2026. The health check is unchanged.)
10. Build the image and run CI once: neither the Dockerfile nor the workflow changes have been executed anywhere.

## 11. Independent verification

An independent verifier tried to reproduce and refute this review on the specialist's branch at `926c49b` (base
`af9bdc1`). It ran the full suite there (131 passed, 11 xfailed; ruff clean), ran `tests/test_sprint_security.py`
against the original `api.py` (23 failed, 4 passed, 5 xfailed, as reported), reverted each fix on its own in a scratch
copy, and measured SEC-01, SEC-03 and SEC-07 with its own scripts. It found every changed path inside this review's
files. Its overall recommendation: **merge with fixes**, all of them documentation, plus two optional code fixes.

| Finding | Verdict | What the verifier did and found |
|---|---|---|
| SEC-01 | confirmed | Own streamed 17.8 MB body: 401 after 92.3 MB heap (wrong key), 413 after 182.6 MB (right key); after the fix 413 after 0 to 3.2 MB. No real server |
| SEC-03 | confirmed | 3 other random 300-row batches: 233, 229, 229 of 300 decisions to review (about 77%, against 94.8% at 500 rows); control and 1e15 rows changed 0; after the fix 422 |
| SEC-07 | confirmed | Exactly the same two fingerprints; decision rule ignored |
| SEC-05 | confirmed | Code review; 300-file fuzz of the tail reader, 0 mismatches; heap and CPU not rerun |
| SEC-02, SEC-04, SEC-08 | confirmed | Regression tests fail on the original and under each revert |
| SEC-03, rounding residual | partially confirmed (the verifier's own observation) | Within the bounds, 1e15 rows moved other accounts' prior amounts through the global running sum: up to 0.17 / 10.2 / 71.5 with 1 / 50 / 500 rows; counts unchanged; no decision changed in its 3 API batches with one such row |
| SEC-06 | partially confirmed | Code review and reverts; it did not run the payload demo (the correction pass did, `verification/pickle_load_demo_head.json`) |
| (none) | refuted | No finding was refuted |
| SEC-09 to SEC-16, Dockerfile, CI | not checked | Read only: no Docker build, no CI run, advisory list not checked |
| Ownership | confirmed | All 39 changed paths are this review's |

Overstatements it listed, and what changed:

| Overstatement | Correction |
|---|---|
| "23 of 27 new tests fail on the original `api.py`" implies 23 behavioural regressions | 21 fail on behaviour, 2 only on the new constants (section 8 and the test file's docstring) |
| SEC-03's 94.8% stated without its dependence on batch size | Summary, table and section 4 give the verifier's 77% at 300 rows and a rerun at 100 / 300 / 500 / 999 rows: 28% / 78% / 94% / 98% |
| The bounds "keep every engineered feature finite" read as rows no longer affecting each other | The `api.py` comment, the summary and section 4 say the bounds did not isolate rows until `sequence.py` summed per account; measured on the original code and at the corrected head; a test pins it |
| SEC-01 summary stated memory exhaustion as fact | The summary now says what was measured (about 5 heap bytes per body byte, ASGI level) and that exhaustion of a real server is an extrapolation; HIGH is kept, with that basis stated |
| SHAP and `/monitor` timings (and "ten requests per second") are single measurements that feed SEC-10's MEDIUM | Reran five and two times (CPU 10% to 45% below the first runs; machine load not recorded); stated as an order of magnitude; the MEDIUM rests on the absence of any limit, said in the table |

Required fixes: all applied. The fourth (the `make docker` hint now gives a container that refuses to score) is
stated in SEC-02 and handed to the Makefile's owner (next step 9). Both optional code fixes are applied: a non-ASCII
pin is now refused with 503 instead of a 500, and a skipped ensemble is logged. Each has a regression test, and each
test was seen to fail with only its fix undone (section 8). Nothing the verifier confirmed was weakened, and no
severity changed.

The second correction pass (2026-12-25) checked the first pass's additions against their files and corrected what did
not match. "Every row with a nonzero prior amount moved" was true with 50 or 500 rows of 1e15, but with one such row
334 of the 349 moved. "Every decision the step rows moved went to `review`" had one exception: `step=2**63-3` at 999
rows sent one row from `review` to `legit`. The load averages quoted for the reruns (4 to 18) are in no file, so they
were removed together with the explanation that rested on them ("lower load"). The rerun differences, recomputed
from unrounded values, are 10% to 45%, not 9% to 46%. Statements about reruns whose files record no commit now say
"the corrected code" rather than a commit. SEC-07 now cites the reproducibility audit's answer to its open question
about `32dbb8fc4dbd2364` (the training machine's thread count, REP-03).

## Cross-audit corrections (26 December 2026)

Made after the sprint's cross-audit check, not by this review or its correction passes. No number was recomputed.

| Item | Where | What changed | Source that decided it |
|---|---|---|---|
| ENGINEERING-01 | Section 3, SEC-07 status | "**open** in the API, which still serves `lineage.model_fingerprint` (2 strict xfail tests)" became "**fixed at integration** (25 December 2026: `lineage.model_fingerprint` returns `decision_fingerprint`, which the API serves ...; the 2 strict xfail tests are ordinary tests)" | `src/fraud_detection/lineage.py` (`model_fingerprint` returns `decision_fingerprint(bundle)`); `src/fraud_detection/api.py` (`/version` and `X-Model-Fingerprint` call `model_fingerprint`); `tests/test_sprint_security.py` (`test_fingerprint_is_the_same_for_every_load_of_a_file`, `test_fingerprint_changes_when_the_decision_rule_changes`: no xfail marker); this review's integration note at the end of SEC-07 |
| ENGINEERING-01 | Section 1, summary item 4 | "but the API still serves the legacy `model_fingerprint`" became "and since the integration of 25 December 2026 the API serves the second (`model_fingerprint` returns `decision_fingerprint`)" | as above |
| ENGINEERING-01 | Section 5, invalidated or overstated, the `/version` and `X-Model-Fingerprint` row | "Overstated: the fingerprint changes with load order (...) and ignores the decision rule (SEC-07)" became "Overstated as reviewed", in the past tense, followed by "Fixed at integration (25 December 2026): `model_fingerprint` returns `decision_fingerprint`, a content hash that covers the decision parameters, leaves out the thread count and gave one value per file in the reproducibility audit's checks (one machine, one set of library versions ...)", so the row agrees with the SEC-07 status and summary item 4 | as above; `lineage.py` (`DECISION_KEYS`: threshold, cost threshold, review band, calibrator, conformal, OOD; `EXECUTION_ONLY`, skipped by the content hash, includes `n_threads`); commit `b2bff71` (25 December 2026, the switch of `model_fingerprint`) |
| ENGINEERING-M1 | Section 1, summary item 4; section 4, SEC-07 | The stability of `joblib.hash` (`717e60b3ac65d891`) is scoped to the served booster: for a random forest it gave a different value in each of 4 fresh processes; the suggested `joblib.hash` fix is marked as not stable for forests, with the reproducibility audit's statement about the OOD detector's isolation forest attributed to it | `docs/reproducibility_audit.md`, REP-04 (one `random_forest.joblib`: 4 `joblib.hash` values in 4 fresh processes, 7 padding bytes per 64-byte tree node; its verification: 3 values in 3 processes, 1 content fingerprint); `lineage.py` (`_feed` reads record arrays field by field) |
| ENGINEERING-05 | Section 1, summary item 3; section 3, SEC-02 status; section 4, SEC-02 (two places); section 9, Dockerfile bullet; section 10, next step 9 | The run command `make docker` prints is no longer `docker run -p 8000:8000 fraud-api`: each place now says the old hint was printed until `69eb23a` (merged in `c2aac5a`, 26 December 2026), and section 1, the SEC-02 status, the SEC-02 behaviour-change paragraph and next step 9 add what the Makefile now prints, `docker run -p 127.0.0.1:8000:8000 -e FRAUD_API_KEY=<secret> fraud-api` (section 4's opening of SEC-02 and the section 9 bullet give the date only). Kept: a container started without a key still answers 503 on scoring and passes the image's health check | `Makefile:139`; `git log -S'docker run -p 8000:8000 fraud-api' -- Makefile` (`69eb23a`); merge `c2aac5a` (`sprint/orch-followups-fix`), an ancestor of this branch; `Dockerfile` (`HEALTHCHECK` on `/health`; `FRAUD_REQUIRE_API_KEY=1`) |
| none (seen while checking ENGINEERING-05) | Section 3, SEC-13 status; section 10, next step 7 | "`.gitignore` is a proposal (not owned)" became "`.gitignore` was a proposal (not owned), done since `69eb23a` (merged in `c2aac5a`, 26 December 2026)", and next step 7 (extend `.gitignore` with `.env.*`, `*.pem`, `*.key`, `id_rsa*`, `credentials.json` and `.netrc`) now says it was done in `69eb23a`, merged in `c2aac5a`. SEC-13's evidence, which describes `.gitignore` at the time of the review, is unchanged | `.gitignore` (its `# secrets` block lists all six patterns); `git log -- .gitignore` (`69eb23a` added them); merge `c2aac5a`'s message (".gitignore covers common secret files"), an ancestor of this branch; `tests/test_sprint_orch_followups.py::test_gitignore_covers_common_secret_files` |
| ENGINEERING-11 | Section 4, SEC-10 | The 8.5 to 11.5 s of CPU for `/monitor?last=100000` is described as one call per run, timed as process CPU time with `tracemalloc` running, next to the performance audit's extrapolation of about 1.5 s of wall time; no cause is given for the difference | `scripts/sprint/a13-security/dos_cost.py` (`tracemalloc.start()` before the single timed `/monitor` call; `time.process_time()`); `docs/performance_audit.md`, PERF-10 (16 / 72 / 301 ms for 1,000 / 5,000 / 20,000 rows, extrapolated to about 1.5 s; median of warm calls, `scripts/sprint/a14-performance/extras.py`) |
| OPERATIONS-03, ENGINEERING-04 | Section 4, SEC-05 (privacy bullet); section 5, survived claims | "identifiers are not logged" and the surviving claim "Account identifiers are never logged" are scoped to the feature payload: the caller's `X-Request-ID` is logged verbatim, so an account id used as the request id reaches the log | `docs/privacy_deep_audit.md`, P-13 (open) and section 13; `src/fraud_detection/api.py` (`request_id_for` returns any header matching `[A-Za-z0-9._-]{1,64}`; every logged row carries `"request_id"`); `tests/test_sprint_privacy.py::test_an_account_id_sent_as_request_id_does_not_reach_the_log` (strict expected failure) |
