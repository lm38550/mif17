import cv2 as cv
gst_str = (
        "icamerasrc ! "
        "videoconvert ! "
        "video/x-raw,format=BGR ! "
        "appsink"
    )

cam = cv.VideoCapture(gst_str, cv.CAP_GSTREAMER)