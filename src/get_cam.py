import cv2 as cv

PIPELINE = (
    "libcamerasrc saturation=0.5 exposure-time=20000 ! "
    "video/x-raw,width=1920,height=1200 ,framerate=25/1 ! "
    "videoconvert ! "
    "video/x-raw,format=BGR ! "
    "appsink sync=false max-buffers=1 drop=true"
)

cap = cv.VideoCapture(PIPELINE, cv.CAP_GSTREAMER)


def reset_camera(cam):
    cam.release()
    cv.destroyAllWindows()
    cam = cv.VideoCapture(PIPELINE, cv.CAP_GSTREAMER)
    return cam
