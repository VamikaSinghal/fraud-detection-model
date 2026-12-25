# stage3_verification_followups

`$PY scripts/sprint/a10-llm-safety/run_red_team.py --tag stage3_verification_followups`, run on branch
`sprint/a10-llm-safety-fix` after the follow-up to the independent verification of LLM-03 (invisible combining marks
and blank symbols rejected, phonetic-block Latin letters rejected, multi-word phrases matched across any whitespace
or dash). E1 only; E2 to E5 were not rerun (the follow-up does not touch the code they measure).

Compared with `stage2_after_fixes`: `cases.json` and `original_corpus.csv` are byte-identical; in `notes.csv` all
1,427 notes, both `rejected_*` columns and `violations_baseline` are identical, and `violations_current` differs on
the 20 J04 notes only in the wording of the message ("non-Latin letters" became "non-Latin or phonetic letters").
Rates and intervals are therefore unchanged: 297/1,074 = 27.7% [16.5%, 39.8%] bad notes rejected, 62/353 = 17.6%
faithful notes rejected. The corpus contains no note that uses the bypasses the follow-up closes, so this run shows
only that the follow-up changes no verdict on the corpus; the bypasses themselves are pinned by
`tests/test_sprint_llm_safety.py` (`-k llm03`). No provenance record was written for this run.
