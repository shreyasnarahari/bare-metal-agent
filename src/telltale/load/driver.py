"""Finite open-loop traffic. Never skip late arrivals or detach running effects."""

import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from threading import Event

from .arrivals import schedule


def timing(scheduled, actual, first, end):
    if not scheduled <= actual <= end or first is not None and not actual <= first <= end:
        raise ValueError("coordinated_omission")
    return dict(
        scheduled_start=scheduled,
        actual_start=actual,
        first_content=first,
        completion=end,
        client_queue=actual - scheduled,
        e2el=end - actual,
        e2el_including_client_queue=end - scheduled,
    )


class OpenLoopScheduler:
    def __init__(self, spec, *, clock=time.monotonic, sleep=None):
        self.spec, self.clock = spec, clock
        self.cancelled = Event()
        self.sleep = sleep or self.cancelled.wait
        self.offsets = schedule(spec)

    def cancel(self):
        self.cancelled.set()

    def run(self, send):
        spec = self.spec
        origin = self.clock()
        pending = set()
        rows = []

        def issue(i, due):
            actual = self.clock()
            first = []

            def content():
                if not first:
                    first.append(self.clock())

            try:
                result = send(i, content)
                status = "ok"
            except Exception:
                result, status = None, "infrastructure"
            end = self.clock()
            return dict(
                index=i,
                warmup=i < spec.warmup,
                result=result,
                status=status,
                **timing(due, actual, first[0] if first else None, end),
            )

        with ThreadPoolExecutor(max_workers=spec.max_outstanding) as pool:
            for index, offset in enumerate(self.offsets):
                due = origin + offset
                if due > self.clock():
                    self.sleep(max(0, due - self.clock()))
                if self.cancelled.is_set():
                    break
                if len(pending) >= spec.max_outstanding:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    rows.extend(f.result() for f in done)
                if self.cancelled.is_set():
                    break
                pending.add(pool.submit(issue, index, due))
            _, late = wait(pending, timeout=spec.drain_s)
            if late:
                self.cancel()
            rows.extend(f.result() for f in pending)
        rows.sort(key=lambda r: r["index"])
        wall = self.clock() - origin
        starts = [r["actual_start"] for r in rows]
        if spec.cooldown_s:
            self.sleep(spec.cooldown_s)
        return dict(
            rows=rows,
            wall_s=wall,
            cancelled=self.cancelled.is_set(),
            drain_exceeded=bool(late),
            achieved_rate=(len(rows) - 1) / (max(starts) - min(starts))
            if len(rows) > 1 and max(starts) > min(starts)
            else None,
            load_not_reached=len(rows) != len(self.offsets)
            or any(r["client_queue"] > 1 / spec.rate for r in rows),
        )
