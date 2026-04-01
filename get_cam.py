import cv2 as cv

PIPELINE = (
    "libcamerasrc saturation=0.5 ! "  # 0.0 = niveaux de gris, 1.0 = normal, >1 = saturé
    "video/x-raw,width=640,height=480,framerate=30/1 ! "
    "videoconvert ! "
    "video/x-raw,format=BGR ! "
    "appsink drop=1"
)

cam = cv.VideoCapture(PIPELINE, cv.CAP_GSTREAMER)
