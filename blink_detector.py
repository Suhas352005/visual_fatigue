class BlinkDetector:
    def __init__(self, ear_threshold=0.21, consec_frames=2):
        self.ear_threshold = ear_threshold
        self.consec_frames = consec_frames
        self.frame_counter = 0
        self.blink_count = 0

    def update(self, ear):
        blink_detected = False

        if ear < self.ear_threshold:
            self.frame_counter += 1
        else:
            if self.frame_counter >= self.consec_frames:
                self.blink_count += 1
                blink_detected = True
            self.frame_counter = 0

        return blink_detected