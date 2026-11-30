"""Scene constants shared by counting and network analysis.

The notebooks defined these numbers separately (and network.ipynb also
hard-coded 1165 / 233 / 2339 inline). They now live in one place.
"""

# Size of the camera frames the YOLO labels refer to (pixels).
W = 2592
H = 1944

# Vertical extent of the feeding band (pixels).
FEEDING_Y_UPPER = 1165
FEEDING_Y_LOWER = 1645

# x boundaries between feeders: F1|F2, F2|F3, F3|F4, F4|F5, F5|F6.
FEEDER_X = [233, 738, 1302, 1883, 2339]
FEEDERS = ["F1", "F2", "F3", "F4", "F5", "F6"]

# Time between two analysed frames (one frame every ~19 s of video).
FRAME_FREQ = "19s"
