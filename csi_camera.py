import subprocess
import threading
import numpy as np
import traitlets


class GstPipeCamera(traitlets.HasTraits):
    """Captures 224x224 BGR frames from the JetBot CSI camera via GStreamer."""
    value = traitlets.Any()

    def __init__(self, width=224, height=224, fps=30):
        super().__init__()
        self.width = width
        self.height = height
        self.frame_bytes = width * height * 3

        # Hardware pipeline: grab 1280x720 from CSI camera and resize to 224x224 BGR
        cmd = [
            "gst-launch-1.0", "-q",
            "nvarguscamerasrc", "!",
            f"video/x-raw(memory:NVMM),width=1280,height=720,format=NV12,framerate={fps}/1", "!",
            "nvvidconv", "!",
            f"video/x-raw,width={width},height={height},format=BGRx", "!",
            "videoconvert", "!",
            "video/x-raw,format=BGR", "!",
            "fdsink", "fd=1"
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=self.frame_bytes * 2
        )

        # Read the first frame to verify the camera pipeline started properly
        raw = self.proc.stdout.read(self.frame_bytes)
        if len(raw) != self.frame_bytes:
            self.stop()
            raise RuntimeError("Camera failed to start. Run: sudo systemctl restart nvargus-daemon")

        self.value = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()
        self.running = True
        self.thread = threading.Thread(target=self._read_loop, daemon=True)
        self.thread.start()

    def _read_loop(self):
        """Continuously updates self.value with the latest camera frame in the background."""
        while self.running:
            raw = self.proc.stdout.read(self.frame_bytes)
            if len(raw) != self.frame_bytes:
                break
            self.value = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 3)).copy()

    def stop(self):
        """Stops the background reader thread and terminates the GStreamer process."""
        self.running = False
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()