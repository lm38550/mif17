import cv2 as cv

gst_str = (
    "gst-launch-1.0 icamerasrc ! "
    "video/x-raw,format=NV12,width=1280,height=960 ! "
    "videoconvert ! "
    "video/x-raw,format=BGR ! "
    "appsink emit-signals=True sync=yes max-buffers=1 drop=True"
)

cam = cv.VideoCapture(gst_str, cv.CAP_GSTREAMER)