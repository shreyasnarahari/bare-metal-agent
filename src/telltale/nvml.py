"""Bounded GPU history with a loopback Prometheus endpoint."""

import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer

from .metrics import number


def sample(api, device):
    fields = {
        "sm_percent": lambda: api.nvmlDeviceGetUtilizationRates(device).gpu,
        "memory_bytes": lambda: api.nvmlDeviceGetMemoryInfo(device).used,
        "power_mw": lambda: api.nvmlDeviceGetPowerUsage(device),
        "clock_mhz": lambda: api.nvmlDeviceGetClockInfo(device, api.NVML_CLOCK_SM),
        "temperature_c": lambda: api.nvmlDeviceGetTemperature(device, api.NVML_TEMPERATURE_GPU),
        "throttle_reasons": lambda: api.nvmlDeviceGetCurrentClocksThrottleReasons(device),
    }
    row = {"time_ns": time.time_ns(), "gaps": {}}
    for key, read in fields.items():
        try:
            value = number(read())
            if key == "sm_percent" and value > 100:
                raise ValueError
            row[key] = value
        except Exception as error:
            row[key] = None
            row["gaps"][key] = type(error).__name__
    return row


class Sampler:
    def __init__(self, api, device, hz=10, capacity=12000):
        if not 10 <= hz <= 20 or capacity < 1:
            raise ValueError("NVML bounds")
        self.api, self.device, self.hz = api, device, hz
        self.rows = deque(maxlen=capacity)
        self.dropped = 0
        self.done = threading.Event()
        self.lock = threading.Lock()

    def snapshot(self):
        with self.lock:
            return list(self.rows)

    def run(self):
        while not self.done.is_set():
            start = time.monotonic()
            row = sample(self.api, self.device)
            row["read_s"] = time.monotonic() - start
            with self.lock:
                self.dropped += int(len(self.rows) == self.rows.maxlen)
                self.rows.append(row)
            self.done.wait(max(0, 1 / self.hz - row["read_s"]))

    def start(self):
        sampler = self

        class Handler(BaseHTTPRequestHandler):
            def setup(self):
                self.request.settimeout(1)
                super().setup()

            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path != "/metrics" or not sampler.rows:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4")
                self.end_headers()
                for k, v in sampler.rows[-1].items():
                    if k not in ("time_ns", "read_s", "gaps") and v is not None:
                        self.wfile.write(f"telltale_gpu_{k} {v}\n".encode())

        self.http = HTTPServer(("127.0.0.1", 0), Handler)
        self.http.timeout = 0.25
        self.threads = [threading.Thread(target=fn, daemon=True) for fn in (self.run, self.http.serve_forever)]
        for thread in self.threads:
            thread.start()
        return self.http.server_port

    def stop(self):
        self.done.set()
        self.http.shutdown()
        self.http.server_close()
        for thread in self.threads:
            thread.join(2)
