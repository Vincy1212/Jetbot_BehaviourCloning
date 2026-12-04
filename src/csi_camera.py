import subprocess
import threading
import numpy as np
import traitlets


# inherit from traitlets.HasTraits so the custom camera class exposes the same
# ".value" interface as the official NVIDIA JetBot camera library, allowing
# compatibility with existing JetBot scripts and widgets
class GstPipeCamera(traitlets.HasTraits):
    # Holds the latest captured frame as a NumPy array so other modules can read camera.value anytime
    value = traitlets.Any()

    def __init__(self, width=224, height=224, fps=30):
        super().__init__()
        self.width = width
        self.height = height
        # Calculate exact byte size per frame (3 bytes per pixel for BGR color channels)
        self.frame_bytes = width * height * 3

        # On NVIDIA Jetson, OpenCV struggles to open the CSI camera directly without GStreamer.
        # Launching gst-launch-1.0 as an external process avoids Python/OpenCV GStreamer build issues
        # and uses NVIDIA hardware acceleration (nvarguscamerasrc and nvvidconv) to capture 720p video
        # and resize it to 224x224 on the GPU before sending raw BGR frames to standard output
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

        # Open a pipe to read the raw binary video stream directly from the GStreamer process
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=self.frame_bytes * 2
        )

        # Read one initial frame synchronously to ensure the camera hardware initialized properly
        # before starting the control loop
        raw = self.proc.stdout.read(self.frame_bytes)
        if len(raw) != self.frame_bytes:
            self.stop()
            raise RuntimeError("Camera failed to start. Run: sudo systemctl restart nvargus-daemon")

        # Convert the raw byte buffer into a writable (height, width, 3) NumPy image array
        self.value = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()

        # Run the frame reader in a background daemon thread so reading from the camera pipe
        # never blocks the main neural network inference loop, and closes automatically on exit
        self.running = True
        self.thread = threading.Thread(target=self._read_loop, daemon=True)
        self.thread.start()

    # Continuously drains the GStreamer pipe in the background so self.value always holds
    # the most recent frame without building up latency in the buffer
    def _read_loop(self):
        while self.running:
            raw = self.proc.stdout.read(self.frame_bytes)
            if len(raw) != self.frame_bytes:
                break
            self.value = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 3)).copy()

    # Stops the background thread and terminates the GStreamer subprocess when shutting down
    # so the CSI camera hardware is released properly for future runs
    def stop(self):
        self.running = False
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()