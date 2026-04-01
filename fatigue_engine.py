import time

class FatigueEngine:
    def __init__(self, window_seconds=60):
        self.window_seconds = window_seconds
        self.blink_timestamps = []

    def record_blink(self):
        self.blink_timestamps.append(time.time())

    def update_window(self):
        now = time.time()
        self.blink_timestamps = [
            t for t in self.blink_timestamps
            if now - t <= self.window_seconds
        ]

    def get_blink_rate(self):
        self.update_window()
        return len(self.blink_timestamps)

    def get_state(self):
        self.update_window()
        rate = len(self.blink_timestamps)

        if rate < 8:
            return "FATIGUE"
        elif rate > 25:
            return "STRAIN"
        else:
            return "NORMAL"