import math
import time

import cv2

from pioneer_sdk import Camera, Pioneer
from pioneer_sdk.aruco_map import ArucoMap

MAP_FILE = "map.txt"
CALIBRATION_FILE = "data.yml"
FLIGHT_HEIGHT = 1.2

ROUTE = [
    (0.0, 0.8, FLIGHT_HEIGHT, 0.0),
    (0.8, 0.8, FLIGHT_HEIGHT, 0.0),
    (0.8, 0.0, FLIGHT_HEIGHT, 0.0),
    (0.0, 0.0, FLIGHT_HEIGHT, 0.0),
]

CORRECTION_GAIN = 0.4
CORRECTION_PERIOD = 0.5
MAX_CORRECTION = 0.5
REACH_THRESHOLD = 0.15


def correct_position(pioneer, target, pose, gain=CORRECTION_GAIN, max_correction=MAX_CORRECTION):
    err_x = target[0] - pose.x
    err_y = target[1] - pose.y
    err_z = target[2] - pose.z

    yaw = pose.yaw
    forward = err_x * math.cos(yaw) + err_y * math.sin(yaw)
    left = -err_x * math.sin(yaw) + err_y * math.cos(yaw)

    def clamp(v):
        return max(-max_correction, min(max_correction, v * gain))

    pioneer.go_to_local_point_body_fixed(x=clamp(forward), y=clamp(left), z=clamp(err_z), yaw=0)


def main():
    pioneer = Pioneer()
    camera = Camera()
    aruco_map = ArucoMap(map_file=MAP_FILE, calibration_file=CALIBRATION_FILE)

    pioneer.arm()
    pioneer.takeoff()
    time.sleep(3)

    point_index = 0
    pioneer.go_to_local_point(*ROUTE[point_index])
    last_correction = 0.0

    while True:
        frame = camera.get_cv_frame()
        pose = None
        if frame is not None:
            pose = aruco_map.estimate_pose(frame)
            aruco_map.draw_debug(frame, pose)
            cv2.imshow("aruco_map_flight", frame)

            now = time.time()
            if pose is not None and now - last_correction > CORRECTION_PERIOD:
                correct_position(pioneer, ROUTE[point_index], pose)
                last_correction = now

        reached = pioneer.point_reached()
        if not reached and pose is not None:
            target = ROUTE[point_index]
            reached = math.hypot(target[0] - pose.x, target[1] - pose.y) < REACH_THRESHOLD

        if reached:
            point_index += 1
            if point_index >= len(ROUTE):
                break
            pioneer.go_to_local_point(*ROUTE[point_index])

        if cv2.waitKey(1) == 27:
            break

    pioneer.land()
    cv2.destroyAllWindows()
    pioneer.close_connection()


if __name__ == "__main__":
    main()
