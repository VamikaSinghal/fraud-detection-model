"""The human review team: capacity, shift, speed, fatigue, accuracy and an explicit overflow rule.

Assumptions (all of them configurable, none of them measured in this repository):

- A transaction sent to review is held: the money does not move until a reviewer decides or the hold ends.
- Reviewers work one shift a day (default 08:00-20:00). The daily capacity is spread evenly over the shift's hours
  and across `headcount` reviewers; unused capacity in an hour is lost, never banked, so no day exceeds capacity.
- The queue is served highest priority first (each policy sets the priority; ties go to the earliest arrival), or
  first-in first-out.
- Accuracy: a fresh reviewer declines a fraud with probability `tpr` and a legitimate payment with probability
  `fpr`. Fatigue is linear in the reviewer's case count that day: by the last case of a full daily load, TPR has
  fallen by `fatigue_tpr` and FPR has risen by `fatigue_fpr`. A team at half load never gets that tired.
- Overflow is explicit. Every held case has a deadline: `sla_hours` after arrival for `approve` and `decline`, which
  then approve or decline it automatically; `max_hold_hours` for `carry`, which keeps the case queued across days
  and approves it only if it is still waiting at that deadline. A policy may give a case its own fallback action
  (the hybrid uses its model decision), which replaces the overflow rule for that case.
- Reviewer decisions use a per-transaction uniform, so the same transaction reviewed under two policies gets the
  same verdict unless fatigue differs (common random numbers).
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from fraud_detection.opsim.config import ReviewConfig

APPROVE, DECLINE = 0, 1
# how a held case ends
REVIEW_APPROVE, REVIEW_DECLINE, OVERFLOW_APPROVE, OVERFLOW_DECLINE = 0, 1, 2, 3


@dataclass
class Resolution:
    ref: np.ndarray
    kind: np.ndarray  # REVIEW_APPROVE | REVIEW_DECLINE | OVERFLOW_APPROVE | OVERFLOW_DECLINE
    time: np.ndarray  # absolute hour the case was resolved
    wait: np.ndarray  # hours held
    fatigue: np.ndarray  # reviewer's load fraction at the decision (nan for overflow)

    @staticmethod
    def empty() -> Resolution:
        return Resolution(np.zeros(0, np.int64), np.zeros(0, np.int8), np.zeros(0), np.zeros(0), np.zeros(0))


class ReviewTeam:
    def __init__(self, cfg: ReviewConfig, capacity_per_day: int):
        self.cfg = cfg
        self.capacity = int(capacity_per_day)
        self.per_hour = self.capacity / cfg.shift_hours
        self.per_reviewer = max(self.capacity / cfg.headcount, 1.0)
        self._queue: list = []  # (key..., ref)
        self._deadlines: list = []  # (deadline, ref)
        self._cases: dict[int, tuple] = {}  # ref -> (arrival, is_fraud, u_review, fallback)
        self._credit = 0.0
        self._day = None
        self._done_today = 0
        self._per_reviewer_done = np.zeros(cfg.headcount, int)
        self.reviewed_by_day: dict[int, int] = {}
        self.max_queue = 0

    # ------------------------------------------------------------------ queue
    def submit(self, ref: np.ndarray, arrival: np.ndarray, priority: np.ndarray, is_fraud: np.ndarray,
               u_review: np.ndarray, fallback: np.ndarray | None = None) -> None:
        sla = self.cfg.max_hold_hours if self.cfg.overflow == "carry" else self.cfg.sla_hours
        for i in range(len(ref)):
            r = int(ref[i])
            fb = -1 if fallback is None else int(fallback[i])
            self._cases[r] = (float(arrival[i]), bool(is_fraud[i]), float(u_review[i]), fb)
            key = (-float(priority[i]), float(arrival[i])) if self.cfg.queue_order == "priority" else \
                (float(arrival[i]),)
            heapq.heappush(self._queue, (*key, r))
            heapq.heappush(self._deadlines, (float(arrival[i]) + sla, r))
        self.max_queue = max(self.max_queue, len(self._cases))

    def __len__(self) -> int:
        return len(self._cases)

    def pending_refs(self) -> list[int]:
        return list(self._cases)

    # ------------------------------------------------------------------ one hour
    def run_hour(self, hour: int) -> Resolution:
        """Review during `hour` (if on shift), then expire cases whose deadline falls by the end of the hour."""
        day = hour // 24
        if day != self._day:
            self._day, self._done_today, self._credit = day, 0, 0.0
            self._per_reviewer_done[:] = 0
        out = {"ref": [], "kind": [], "time": [], "wait": [], "fatigue": []}
        hod = hour % 24
        on_shift = (hod - self.cfg.shift_start) % 24 < self.cfg.shift_hours
        if on_shift:
            self._credit = min(self._credit + self.per_hour, self.per_hour + 1.0)  # idle time is not banked
            n = min(int(self._credit), self.capacity - self._done_today)
            k = 0
            while k < n and self._queue:
                ref = heapq.heappop(self._queue)[-1]
                if ref not in self._cases:  # already expired
                    continue
                arrival, is_fraud, u, _ = self._cases.pop(ref)
                j = int(np.argmin(self._per_reviewer_done))  # next case goes to the least-loaded reviewer
                load = self._per_reviewer_done[j] / self.per_reviewer
                self._per_reviewer_done[j] += 1
                tpr = np.clip(self.cfg.tpr - self.cfg.fatigue_tpr * load, 0.0, 1.0)
                fpr = np.clip(self.cfg.fpr + self.cfg.fatigue_fpr * load, 0.0, 1.0)
                declined = u < (tpr if is_fraud else fpr)
                t = hour + (k + 0.5) / max(n, 1)
                out["ref"].append(ref); out["kind"].append(REVIEW_DECLINE if declined else REVIEW_APPROVE)
                out["time"].append(t); out["wait"].append(max(t - arrival, 0.0)); out["fatigue"].append(load)
                k += 1
            self._credit -= k
            self._done_today += k
            self.reviewed_by_day[day] = self.reviewed_by_day.get(day, 0) + k
        end = hour + 1.0
        while self._deadlines and self._deadlines[0][0] <= end:
            deadline, ref = heapq.heappop(self._deadlines)
            if ref not in self._cases:
                continue
            arrival, _, _, fb = self._cases.pop(ref)
            action = fb if fb >= 0 else (DECLINE if self.cfg.overflow == "decline" else APPROVE)
            out["ref"].append(ref); out["kind"].append(OVERFLOW_DECLINE if action == DECLINE else OVERFLOW_APPROVE)
            out["time"].append(deadline); out["wait"].append(deadline - arrival); out["fatigue"].append(np.nan)
        return Resolution(np.array(out["ref"], np.int64), np.array(out["kind"], np.int8), np.array(out["time"]),
                          np.array(out["wait"]), np.array(out["fatigue"]))
