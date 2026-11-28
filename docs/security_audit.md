# Security review of the scoring service

_Sprint agent a13-security, 2026-11-28. Reviewed: `src/fraud_detection/api.py`, the request log, model loading, the
Dockerfile and `.dockerignore`, `.github/workflows/ci.yml`, `uv.lock`, the working tree and the full git history.
Starting point: commit `af9bdc1` (sprint branch). Fixes are on branch `sprint/a13-security`. Data: the synthetic
PaySim-shaped dataset from `fraud_detection.synth` and the baseline model copied from the sprint baseline (HGB +
isotonic calibrator + review band + OOD detector, 5-member ensemble). Nothing here was run on real PaySim, and no
number here is a benchmark. Every number comes from a command in the "Reproduce" column. The tables are in
`experiments/results/a13-security/`. The registry records are in `experiments/registry/a13-security/`. The "before"
records were made at commit `c23c827`, which still had the original `api.py`; the "after" records were made at
`328df35`, which has the fixes. All 12 records validate with `fraud-registry validate --study a13-security`._

## 1. Summary: what matters most

1. **An unauthenticated caller can exhaust the server's memory, even with an API key configured (SEC-01, HIGH,
   fixed).** FastAPI reads and JSON-parses the whole request body before it runs the API-key dependency, and nothing
   in the stack limits the body size: uvicorn 0.54 has no such option, and the app did not use one. With a wrong
   key, a 78 MB body cost 387 MB of Python heap and 1.35 s of CPU before the 401, linear at about 5 heap bytes per
   body byte. The "max 1000 transactions per request" check runs only after the whole list has been validated: an
   authorised 19.5 MB batch used 186 MB before its 413. Fix: a pure-ASGI body limit (2 MiB default,
   `FRAUD_MAX_BODY_BYTES`). It refuses an oversized body before it is read or authenticated, and cuts off a chunked
   upload after 2 of its 40 chunks. After the fix, the same 78 MB body is refused with 413 after 2.3 MB of heap and
   0.01 s of CPU. The worst case is now about 10 MB of heap per request, for a body just under the limit.
2. **One row can change the decisions of most other rows in its batch (SEC-03, MEDIUM, new).** The schema let
   `+inf` through (`ge=0` admits it, and `1e400`, which is valid JSON syntax, parses to it) and put no upper bound on
   `step`. The account-history features come from the batch itself, through an int64 sort key
   `codes * (max step + 2) + step` and one running sum over all accounts. One extra row with `step = 2**62 - 2` gives
   every fourth account the same key base, so unrelated accounts count each other's rows as history. In 5 random
   500-row test batches, the share of rows with a new destination fell from 0.956 to 0.009 and **2,343 of 2,473
   legit decisions became `review`** (review share 1.1% to 94.8%). The same row without the trick changed nothing.
   `step = 2**63 - 3` does the same and drives counts as low as -491. An infinite amount gives every row sorted after
   it NaN history amounts (5 decisions changed in 2,500, 3 of them to `legit`). Fixed at the API boundary (finite
   money, at most 1e15; `step` at most 1e9). The root cause is still in `sequence.py` and in `schema.validate`, which
   also accepts infinite amounts. Both are pinned by strict expected-failure tests.
3. **The API is open by default and gives any caller a precise evasion oracle (SEC-02/09/10, MEDIUM).** With
   `FRAUD_API_KEY` unset or empty, every endpoint answers. The shipped container listens on 0.0.0.0, with no key, no
   rate limit and no concurrency limit. Any caller gets raw and calibrated probabilities, ensemble spread, OOD score
   and SHAP reasons, and `/health` publishes the threshold (0.6053), the review band ([0.0091, 0.9]) and whether auth
   is on. The threat model's "No raw score returned to end customers" is not something the code enforces. Partial
   fix: `FRAUD_REQUIRE_API_KEY=1` makes the scoring endpoints answer 503 until a key is set, and the Docker image
   now sets it.
4. **The model fingerprint is not an identifier of the model (SEC-07, MEDIUM, new, open in `lineage.py`).** The same
   `best.joblib` fingerprints as `d26f74f8446a19e3` on the first load in a process and `14d996807a2b53a1` on every
   later load. The cause is that `pickle.dumps` memoises by object identity. The fingerprint also ignores the
   threshold, review band, calibrator and OOD detector, which decide the outcome. `X-Model-Fingerprint` therefore
   neither ties a decision to a decision rule nor detects a tampered file. `joblib.hash` of the estimator is stable
   (`717e60b3ac65d891` across loads and processes).
5. **Loading a model runs whatever is in the file, and nothing checks the file first (SEC-06, MEDIUM, opt-in fix).**
   A tampered `best.joblib` ran its payload, the API went on serving with status 200, and the fingerprint and
   estimator hash were identical to the genuine model's. `ensemble.joblib` was loaded whenever it existed, so
   anyone who can write to `models/` can drop one in, and the container ran as root with a writable model. Fix:
   optional `FRAUD_MODEL_SHA256` / `FRAUD_ENSEMBLE_SHA256` digest pins, checked on the bytes before unpickling. An
   unpinned ensemble is skipped when the model is pinned. The image now runs as an unprivileged user.
6. **`/monitor` costs grow with the whole log, and one truncated line breaks it (SEC-05, MEDIUM, fixed).** The log
   gains 888 bytes per scored row and is never rotated. `/monitor` read the entire file for any window: on a
   100,000-row log (88.8 MB), `last=10` used 183 MB of heap, and `last=100000` used 562 MB and 11.5 s of CPU. A line
   cut short by a crash mid-write made `/monitor` answer 500 (JSONDecodeError) until it left the window. Fixed:
   `/monitor` now reads only the tail it needs, and malformed lines are counted and skipped. `last=10` now peaks at
   0.18 MB. The largest window still costs 512 MB and 10 s of CPU, because that is the window itself.
7. **Checked and not found:** credentials in the tree or in 96 commits of history (0 hits with 13 high-signal
   patterns plus a generic rule; the scanner found 6 of 6 planted fakes); corruption of the log by concurrent
   writers (refuted, 0 bad lines in 80,000 concurrent writes); CORS or CSRF exposure; pickles among the benchmark
   downloads; and any published advisory against the locked versions of the serving stack (medium confidence, see
   section 7).

Strength of these conclusions: SEC-01, SEC-03, SEC-05, SEC-06 and SEC-07 are deterministic and reproduce exactly
(statistically convincing as mechanisms). The decision counts in SEC-03 come from 5 batches of one synthetic
dataset: convincing for this data, suggestive for any other. The CPU and wall-clock figures were taken on a machine
shared with about twenty agents (load average 27 to 49 on 8 cores, swap nearly full). Treat them as orders of
magnitude, and trust heap sizes and status codes more than timings.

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

Not done: no real HTTP server was started and no Docker image was built (Docker is not installed here). Everything
ran at the ASGI level, which is where the vulnerable code paths are. `uvicorn --help` (0.54.0) lists no request-body
limit, so the ASGI-level results should carry over to uvicorn, but I did not measure that.

## 3. Findings

Severity scale: **CRITICAL**, remote and without credentials, compromises decisions or data at scale. **HIGH**,
remote and unauthenticated loss of availability or of decision integrity in the shipped configuration. **MEDIUM**,
needs some access (a key, a row in someone else's batch, write access to `models/`) or a particular deployment, or
breaks a traceability claim the project makes. **LOW**, defence in depth, error handling or minor disclosure.
**NOT AN ISSUE**, tested and refuted, or checked and fine.

| ID | Severity | Finding | Evidence | Reproduce | Status |
|---|---|---|---|---|---|
| SEC-01 | HIGH | No request-body limit; the body is parsed before auth; the 1000-row cap runs after full validation | Wrong key: 1.95 / 19.5 / 78 MB bodies → 401 after 9.7 / 96.6 / 386.5 MB heap (4.96 bytes per body byte), 1.35 s CPU at 78 MB. Malformed JSON with a wrong key → 422, so parsing happens before auth. Authorised 100,000 rows (19.5 MB) → 413 after 186 MB. `api.py:214-217` (old) | `dos_cost.py body --rows N --key wrong\|right`; `probe_api.py` (auth_order) | **fixed** (`BodySizeLimit`, 2 MiB). After: 19.5 and 78 MB → 413 after 2.3 MB heap and 0.01 s CPU. Parsing still precedes auth below the limit (at most ~10 MB heap per request) |
| SEC-02 | MEDIUM | Auth fails open when `FRAUD_API_KEY` is unset or empty; no rate or concurrency limit; the shipped container is open on 0.0.0.0 | Auth matrix: key unset or `""` → `/predict` 200, `/predict/batch` 200, `/monitor` reachable. `require_api_key` returns when `expected` is falsy (`api.py:92-95` old). Dockerfile and `make docker` set no key | `probe_api.py` (auth) | **partly fixed**: `FRAUD_REQUIRE_API_KEY=1` → 503 until a key is set, on by default in the image. Rate limiting is still open |
| SEC-03 | MEDIUM | One row changes other rows' history features and decisions (+inf accepted; `step` unbounded; int64 key overflow and a global running sum in `sequence.add_history`) | 5 × 500-row batches: `step=2**62-2` → new-destination share 0.956 → 0.009, decisions changed 464-473 per batch (2,343 of 2,500, all legit → review); `step=2**63-3` → 2,346 changed, counts as low as -491; `amount=1e400` → all 500 rows NaN history amounts, 5 of 2,500 changed (3 to legit); control row → 0. `sequence.py:30-44`, `api.py:49-57` (old) | `batch_contamination.py --trials 5 --batch 500` | **fixed at the API** (finite, ≤1e15, `step` ≤1e9). **Open** in `sequence.py` and `schema.py` (strict xfail) |
| SEC-04 | LOW | Rejected inputs answered 500 instead of 422/200 | NaN in any money field or `step=Infinity` → the 422 handler cannot serialise NaN → 500 (`responses.py` render). `step ≥ 2**63-1` → OverflowError at `sequence.py:33`. `[]` → KeyError at `features.py:13`. 9 of 38 probe cases → 500 | `probe_api.py` (inputs) | **fixed** (JSON-safe 422 handler; bounds; `[]` → 200 `[]`) |
| SEC-05 | MEDIUM | `/monitor` reads the whole, never-rotated log; one truncated line → 500; non-finite values written as `Infinity` | 888 B per row; 100,000-row log: `last=10` → 183 MB heap, `last=100000` → 562 MB, 11.5 s CPU. Truncated line → 500 JSONDecodeError. An `Infinity` token was logged (`api.py:229`, old) | `dos_cost.py monitor --log-rows 100000 --last 10\|100000`; `probe_api.py` (monitor_poison) | **fixed** (tail read, malformed lines skipped and counted). After: `last=10` → 0.18 MB heap; a truncated line → 200. `last=100000` still costs 512 MB and 10.2 s CPU. Rotation, retention and a smaller maximum window: proposals |
| SEC-06 | MEDIUM | Model pickles loaded without an integrity check; `ensemble.joblib` can be dropped in; container ran as root with a writable model | The tampered `best.joblib` ran its payload, `/predict` 200, fingerprint and estimator hash unchanged. The old API ignored a pin. `api.py:98-103, 136-139` (old); `Dockerfile` (no `USER`) | `pickle_load_demo.py` | **fixed, opt-in** (`FRAUD_MODEL_SHA256`, `FRAUD_ENSEMBLE_SHA256`; non-root image). The release gate still unpickles the challengers it vets |
| SEC-07 | MEDIUM | `model_fingerprint` depends on load order and ignores the decision rule | First load `d26f74f8446a19e3`; second and later loads `14d996807a2b53a1`; two fresh subprocesses `d26f74f8446a19e3`. Threshold, review band, calibrator and OOD removed → same fingerprint. `joblib.hash` stable. `lineage.py:41-45` | `fingerprint_stability.py` | **open** (`lineage.py` not owned; 2 strict xfail tests) |
| SEC-08 | LOW | Request-id check uses `match` with `$`, so `"id\n"` passes; caller-chosen ids are not unique | `request_id_for("case-1\n") == "case-1\n"`. Not reachable over HTTP/1.1, where h11 never delivers a newline in a header value. Two different transactions were logged under one id | `probe_api.py` (request_id) | **fixed** (`fullmatch`). Server-side unique id: proposal |
| SEC-09 | LOW | Unauthenticated disclosure: threshold, review band, attachments, auth status, fingerprint, `promoted_from` path; `X-Model-Fingerprint` on 401s; `/docs` and `/openapi.json` (env var names, log path) | `probe_api.py` (disclosure) | same | **open** (`test_api.py` relies on an open `/health`); proposal |
| SEC-10 | MEDIUM | CPU amplification without rate limits | A 208 KB, 1000-row batch costs 0.32 s CPU, or 0.86 s with SHAP reasons (`explain=true`). About ten such requests per second saturate 8 cores | `dos_cost.py explain --rows 1000` | **open**; proposal (cap explain batch size, `--limit-concurrency`, proxy rate limit) |
| SEC-11 | MEDIUM | Image and CI ignore `uv.lock`; uv unpinned; base image tag-pinned; floors admit vulnerable versions | Dockerfile `uv pip install -e ".[serve]"` and CI `uv pip install -e ".[dev,serve,llm]"` do not read the lock, and there are no hashes. `pip install uv` was unpinned. `fastapi>=0.115` permits Starlette < 1.0.1 (CVE-2026-48710). The shared venv differs from the lock (numpy 2.4.6 vs 2.5.5, shap 0.51.0 vs 0.54.1, xgboost 3.2.0 vs 3.4.1) | `lock_closure.py`; reading | **partly fixed** (uv pinned to 0.13.8); lock-based install is a proposal |
| SEC-12 | LOW | CI token permissions default; actions pinned by tag | No `permissions:` block; `actions/checkout@v4`, `astral-sh/setup-uv@v5` (third party), `actions/upload-artifact@v4`; no secrets used; `pull_request`, not `pull_request_target` | reading | **partly fixed** (`permissions: contents: read`, `persist-credentials: false`). SHA pinning is a proposal |
| SEC-13 | NOT AN ISSUE (LOW gaps) | Secrets in the tree or history | 0 high-signal and 0 generic hits in 96 commits on all branches (4.7 MB of history) and 179 files. The scanner's self-test found 6 of 6 planted fakes. `.gitignore` covers `.env` and `kaggle.json` but not `.env.*`, `*.pem`, `id_rsa`, `credentials.json` or `.netrc` | `secret_scan.py` | `.dockerignore` now excludes them and `.claude/`; `.gitignore` is a proposal (not owned) |
| SEC-14 | NOT AN ISSUE | Concurrent writers corrupt request-log lines (hypothesis) | 5 trials × 8 threads × 2,000 rows and 3 × 4 concurrent 1000-row requests: 0 unparseable lines, 0 lost. CPython flushes whole `write()` calls (raw writes of 8,880 bytes = 10 lines) and each `_log` write is one line | `log_interleave.py`; `probe_api.py` | refuted |
| SEC-15 | NOT AN ISSUE | CORS, CSRF, downloads, site | No CORS headers; preflight 405; `text/plain`, form and missing content-type posts → 422 (not parsed as JSON). Benchmark downloads: HTTPS, sha256 lock, parquet/CSV only. Site: mistune `escape=True` | `probe_api.py` (cors); reading | fine |
| SEC-16 | INFO | Known advisories against locked versions | None found for the serving closure or the dev extras (section 7); medium confidence | section 7 | none |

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

Extrapolating the linear trend (measured only up to 78 MB, so this part is an estimate): on an 8 GB host, a single
1.6 GB upload, or a handful of concurrent 300 MB ones, would need more heap than the machine has. The
"max 1000 transactions" check (`predict_batch`) bounds scoring work, not parsing.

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
the Docker image, runs `uvicorn --host 0.0.0.0` with no key, and `make docker` suggests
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
`-e FRAUD_API_KEY=...` now scores nothing; `-e FRAUD_REQUIRE_API_KEY=0` restores the old behaviour. Local
`make serve` and the tests are unchanged. Tests: `test_require_api_key_fails_closed_without_a_key` and
`test_without_the_switch_the_api_stays_open_as_documented`.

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

Reading: in this synthetic data, repeat destinations (mules) are the fraud signal. Making every destination look
established pushes calibrated scores into the review band [0.0091, 0.9), so one row floods the review queue: a
denial of service against the analysts and a hold on the customers in that batch. The infinite-amount case is
small here (5 of 2,500), but it moves decisions in both directions. Who can do it: anyone who can put a row into a
batch, whether an API client (anyone at all, when auth is off) or an upstream feed that passes malformed values.
A real ledger would not produce `step = 4.6e18`, so the accidental route is unlikely. The deliberate route needs
control of `step`, which the API takes from the caller. Strength: the mechanism is deterministic. The decision
counts are convincing for this model and data and directionally suggestive elsewhere; they depend on what the model
learned from history features.

Fix in `api.py`: money fields `ge=0, le=1e15, allow_inf_nan=False`, and `step` `ge=0, le=10**9` (about 114,000
years of hours). These keep every engineered feature finite and keep `1000 * (1e9 + 2)` far below `2**63`. The
values the API now accepts are pinned by `test_largest_accepted_values_still_score`. The extreme values are refused
with 422 (`test_non_finite_and_out_of_range_numbers_are_refused`, 8 cases, and
`test_an_extreme_row_cannot_ride_along_in_a_batch`). **Still open, outside my files:** `sequence.add_history`
(`test_history_of_unrelated_accounts_survives_a_huge_step`, `test_history_amounts_of_other_accounts_stay_finite`) and
`schema.validate`, which treats nulls and negatives as errors but accepts `inf`, so `fraud-predict` and
`fraud-monitor` on a CSV still have the problem (`test_schema_rejects_infinite_amounts`). Suggested root fix: group
by account with a stable sort on `(code, step)` instead of an arithmetic key, take the running sum per group, and
reject non-finite values in `schema.validate`.

### SEC-04: 500s on inputs that should be refused

The default FastAPI 422 handler echoes each offending `input`. When that input is NaN or inf, `JSONResponse`
(`allow_nan=False`) raises, and the caller gets 500 for an input the schema had correctly rejected. There were three
more 500s: `step ≥ 2**63-1` (OverflowError in `sequence.py`), `step = 10**30`, and an empty batch (KeyError in
`features.engineer`). These are not persistent, because no row is logged, but they are free for any caller and
produce server-side tracebacks. The 500 body is Starlette's plain "Internal Server Error", with no trace or path in
the response. The 503 details name make targets ("run make train && make evaluate"), which is harmless.

Fix: a JSON-safe validation handler (non-finite echoes become `"nan"`/`"inf"`), the bounds above, and `[]` returns
`[]`. Tests: `test_nan_input_is_a_422_not_a_500` (3 fields) and `test_empty_batch_is_an_empty_answer_not_a_500`.

### SEC-05: the request log and /monitor

- Growth: 888.5 bytes per scored row, with no rotation or retention. A 1000-row request (0.21 MB in) appends about
  0.89 MB, about 4x the bytes received. When auth is off, anyone can fill the disk at that rate.
- Cost: `/monitor` did `path.read_text().splitlines()[-last:]`, so its memory followed the whole file, not the
  window. On a 100,000-row (88.8 MB) log, `last=10` peaked at 183 MB of heap and `last=100000` at 562 MB, with 11.5 s
  of CPU (23.5 s wall on the loaded machine). `/monitor` runs in the scoring process, so a large log can take the
  scorer down with it.
- Robustness: a line cut short (a crash or a full disk mid-write) merges with the next line, `json.loads` raises,
  and `/monitor` answers 500 for as long as that line is inside the window, which can be up to 100,000 rows.
- Strict JSON: non-finite features were written as `Infinity`, which RFC 8259 parsers (`jq`, browsers, most log
  pipelines) reject. After the SEC-03 fix the API can no longer produce them.
- Privacy (confirms AUD-21): rows hold exact amounts, balances and `step`; identifiers are not logged. The file is
  created with the process umask (0644 here), so any local user can read it.

Fix: `_tail_lines` reads backwards in 64 KiB blocks until it has `last + 1` newlines, so memory follows the window.
`_parse_log` skips and counts lines that are not valid JSON objects with `features` and `decision`. `MonitorStatus`
gains `malformed_lines`, an additive change. Tests: `test_monitor_skips_a_line_cut_short_by_a_crash` (500 before;
now 200, n = 49, one malformed line), `test_monitor_memory_follows_the_window_not_the_log` (peak heap under a
quarter of an 18 MB log for `last=10`), and `test_monitor_window_is_the_last_rows`. Rotation, retention and file
permissions remain proposals.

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
  same test metrics. I cannot tell from here whether that is a different estimator or the same one pickled under
  other library versions.
- The fingerprint covers neither the threshold, the review band, the calibrator, the OOD detector nor the conformal
  quantiles. Changing all of them leaves it unchanged, yet those are what turn a score into `legit` / `review` /
  `fraud`. "`/version` and `X-Model-Fingerprint` tie every decision to a model" (THREAT_MODEL) holds for the
  estimator at best, and not for the decision.

`joblib.hash(bundle["model"])` gave `717e60b3ac65d891` on every load and in a fresh process, because joblib's hasher
does not memoise strings. Suggested fix in `lineage.py`: hash `joblib.hash` of the estimator together with the
decision parameters, and keep the file SHA-256 separately as the integrity value (SEC-06). Pinned by
`test_fingerprint_is_the_same_for_every_load_of_a_file` (runs in a fresh subprocess) and
`test_fingerprint_changes_when_the_decision_rule_changes`.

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
- **SEC-10.** At 0.86 s of CPU per 1000-row explained batch (0.32 s without SHAP), about ten requests per second
  saturate this 8-core machine, and `/monitor?last=100000` costs 11.5 s of CPU per call. Proposals: allow
  `explain=true` only for small batches (e.g. ≤ 50 rows), run uvicorn with `--limit-concurrency`, and rate-limit
  per key at a proxy.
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

## 5. Claims checked

**Invalidated or overstated**

| Claim | Where | Verdict |
|---|---|---|
| "max 1000 transactions per request" bounds a request's cost | `api.py`, `/predict/batch` | Invalid: enforced after the whole body is parsed and validated (SEC-01) |
| "validated input" | SPEC.md, "Can it be served safely?" | Partly: +inf, 1e300 and unbounded `step` were accepted, and NaN gave 500 (SEC-03/04); fixed |
| "No raw score returned to end customers; API keys and rate limits are the deployer's job" | THREAT_MODEL.md | Not a property of the code: the API returns raw scores and reasons to any caller, auth is off by default and there is no rate limiting (SEC-02/10) |
| "`/version` and `X-Model-Fingerprint` tie every decision to a model" | THREAT_MODEL.md, api.py | Overstated: the fingerprint changes with load order and ignores the decision rule (SEC-07) |
| "a privacy-safe request log" | README.md | Overstated: pseudonymous (AUD-21, confirmed), unbounded, world-readable by default (SEC-05) |
| Infrastructure security of the serving host is out of scope | THREAT_MODEL.md | Reasonable for the host, but the repo ships the container, and it ran as root, open, without limits (SEC-02/06) |

**Survived**

| Claim | Evidence |
|---|---|
| Account identifiers are never logged (`api.py` docstring) | Logged rows hold only engineered features. `nameOrig`/`nameDest` are dropped in `features.engineer` (`destIsMerchant` is a boolean), and `tests/test_api.py` checks it |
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
| SHAP cost | `$PY scripts/sprint/a13-security/dos_cost.py explain --rows 1000` | 1 timed request after warm-up | 0.32 s vs 0.86 s CPU | Single measurement, loaded machine: ±50% would not surprise me |
| Pickle load | `$PY scripts/sprint/a13-security/pickle_load_demo.py` | 1 | payload ran; fingerprint unchanged | Deterministic |
| Fingerprint stability | `$PY scripts/sprint/a13-security/fingerprint_stability.py` | 2 in-process loads, 2 subprocesses | 2 distinct fingerprints for one file | Deterministic on this machine. The mechanism (string identity at unpickling) may differ across Python versions |
| Log writers | `$PY scripts/sprint/a13-security/log_interleave.py --trials 5` | 80,000 concurrent lines | 0 bad | Refutes corruption for CPython 3.11 on APFS; not proven for other filesystems or Python builds |
| Secret scan | `$PY scripts/sprint/a13-security/secret_scan.py` | 96 commits (all branches), 179 files, plus 6 planted fakes | 0 hits; 6 of 6 fakes found | Regex scanning misses unusual formats; a key pasted as a split string would not be found. Other agents' branches keep growing, so the commit count changes between runs |
| After-fix runs | the same commands with `after/` outputs, then `record_results.py --phase after` | same | section 8 | same |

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
| Batch extra row `step=2**62-2` | 200; 2,343 of 2,500 decisions changed | 422; nothing scored |
| Batch control row | 0 changed | 0 changed (same decisions: 2473 / 27 / 0) |
| Tampered `best.joblib`, pinned | payload ran (pin ignored) | 503, payload did not run |
| Tampered `best.joblib`, not pinned | payload ran | payload ran (pinning is opt-in) |
| Request id `"case-1\n"` | kept | replaced |
| 1000-row batch CPU, plain / SHAP | 0.32 / 0.86 s | 0.41 / 0.97 s (code path unchanged; the difference is machine load) |

Unchanged on purpose: the API stays open when no key is set and `FRAUD_REQUIRE_API_KEY` is not set, so local use
and `tests/test_api.py` behave as before. `/health` and `/version` are unchanged. Small malformed bodies are still
parsed before the key check (FastAPI's order), now with at most about 10 MB of heap per request.

Full test suite with the fixes: `$PY -m pytest -q`: 131 passed, 11 xfailed (baseline 104 passed, 6 xfailed, plus 27
new tests and 5 new strict expected failures). Ruff is clean. On the original `api.py`, 23 of the 27 new tests fail.
The 4 that pass are compatibility checks (the API stays open without the switch; a genuine pinned model and a
pinned ensemble load; the `/monitor` window).

## 9. Open uncertainties

- The real-server behaviour of SEC-01 (uvicorn plus h11 buffering, proxies in front) was reasoned from code and
  `uvicorn --help`, not measured. A reverse proxy with `client_max_body_size` would mitigate it independently.
- SEC-03's decision effect depends on the model's use of history features. On real PaySim, or with the history
  store AUD-25 calls for, the size of the flip could be very different. The overflow and the NaN mechanism do not
  depend on the data.
- SEC-07's two-fingerprint mechanism was observed with CPython 3.11.16, numpy 2.4.6 and scikit-learn 1.9.1. It
  depends on string interning during unpickling, which other versions may handle differently. The scope gap does
  not depend on versions.
- The dependency review is not a scan. Advisories published after my searches, or for packages I did not search,
  are not covered.
- The Dockerfile changes were not built (no Docker here). They are standard (`useradd`, `USER`, a pinned uv, extra
  `ENV` lines), but a build is the real test. `NUMBA_CACHE_DIR` and `MPLCONFIGDIR` point at `/tmp`, so libraries that
  cache to the home directory still work as the unprivileged user.
- The CI changes were not run. `permissions: contents: read` is enough for checkout and `upload-artifact@v4`, which
  uses the runtime token, but I have not seen a run.
- All timing figures come from a machine shared with many agents (load average 27-49, swap nearly full).

## 10. Recommended next steps (proposals; not implemented)

1. Fix the root cause of SEC-03 in `sequence.py` (per-account grouping, no arithmetic key, per-group running sums)
   and reject non-finite values in `schema.validate`. Then turn the three strict xfails into passing tests.
2. Replace `model_fingerprint` with `joblib.hash` of the estimator plus the decision parameters, and keep the file
   SHA-256 as a separate integrity value written by `fraud-lineage` and checked by `--strict`. Serve both.
3. Make auth fail closed everywhere (not only in the image). Support several keys for rotation. Rate-limit per key.
   Cap `explain=true` to small batches. Run uvicorn with `--limit-concurrency`.
4. Install from the lock with hash checking in the image and CI (`uv sync --frozen`/`--locked`), pin the base image
   by digest and the actions by SHA, and raise the `fastapi` floor.
5. Rotate the request log by size, keep it for a stated period, create it with mode 0600, and log a server-side
   unique id next to the caller's. Lower `/monitor`'s maximum window (100,000 rows cost about 0.5 GB and 10 s of
   CPU per call) or compute it on a sample.
6. Shrink unauthenticated `/health` to status only, put `/version` behind the key when one is set, and disable
   `/docs` in production.
7. Extend `.gitignore` with `.env.*`, `*.pem`, `*.key`, `id_rsa*`, `credentials.json` and `.netrc`.
8. Treat the release gate's input as untrusted: refuse a challenger whose file digest is not on an allow-list
   written by the training job, or move the estimator to a non-executable format (skops, ONNX).
