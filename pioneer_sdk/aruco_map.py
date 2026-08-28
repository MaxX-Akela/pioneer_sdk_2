import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class MarkerPlacement:
    id: int
    size: float
    x: float
    y: float
    z: float
    yaw: float


@dataclass
class MarkerObservation:
    id: int
    weight: float
    x: float
    y: float
    z: float
    yaw: float


@dataclass
class MapPose:
    x: float
    y: float
    z: float
    yaw: float
    n_markers: int
    markers: List[MarkerObservation] = field(default_factory=list)


def _load_camera_calibration(path: str) -> Tuple[np.ndarray, np.ndarray]:
    cv_file = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    camera_matrix = cv_file.getNode("mtx").mat()
    dist_coeffs = cv_file.getNode("dist").mat()
    cv_file.release()
    if camera_matrix is None or dist_coeffs is None:
        raise ValueError(f"Could not read 'mtx'/'dist' nodes from {path!r}")
    return camera_matrix, dist_coeffs


def _rotation_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _polygon_area(points: np.ndarray) -> float:
    x, y = points[:, 0], points[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _weighted_circular_mean(angles: np.ndarray, weights: np.ndarray) -> float:
    sin_sum = float(np.sum(weights * np.sin(angles)))
    cos_sum = float(np.sum(weights * np.cos(angles)))
    if sin_sum == 0.0 and cos_sum == 0.0:
        return 0.0
    return math.atan2(sin_sum, cos_sum)


class ArucoMap:
    def __init__(
        self,
        map_file: str,
        camera_matrix: Optional[np.ndarray] = None,
        dist_coeffs: Optional[np.ndarray] = None,
        calibration_file: Optional[str] = None,
        aruco_dict=cv2.aruco.DICT_6X6_50,
        detector_params=None,
        camera_yaw_offset: float = 0.0,
        min_weight: float = 1.0,
    ):
        if calibration_file is not None:
            camera_matrix, dist_coeffs = _load_camera_calibration(calibration_file)
        if camera_matrix is None or dist_coeffs is None:
            raise ValueError("Provide either camera_matrix/dist_coeffs or calibration_file")

        self.camera_matrix = np.asarray(camera_matrix, dtype=np.float64)
        self.dist_coeffs = np.asarray(dist_coeffs, dtype=np.float64)
        self.camera_yaw_offset = camera_yaw_offset
        self.min_weight = min_weight

        self._markers: Dict[int, MarkerPlacement] = self._load_map(map_file)
        self._rotations = {mid: _rotation_z(m.yaw) for mid, m in self._markers.items()}

        dictionary = (
            aruco_dict if isinstance(aruco_dict, cv2.aruco.Dictionary) else cv2.aruco.getPredefinedDictionary(aruco_dict)
        )
        params = detector_params if detector_params is not None else cv2.aruco.DetectorParameters()
        self._detector = cv2.aruco.ArucoDetector(dictionary, params)

        self._solvepnp_flag = cv2.SOLVEPNP_ITERATIVE

    @staticmethod
    def _load_map(map_file: str) -> Dict[int, MarkerPlacement]:
        markers: Dict[int, MarkerPlacement] = {}
        with open(map_file, "r") as f:
            for line_no, raw_line in enumerate(f, start=1):
                line = raw_line.split("#", 1)[0].strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 6:
                    raise ValueError(f"{map_file}:{line_no}: expected 'id size x y z yaw', got: {raw_line!r}")
                marker_id = int(parts[0])
                size, x, y, z, yaw = (float(v) for v in parts[1:])
                if marker_id in markers:
                    raise ValueError(f"{map_file}:{line_no}: duplicate marker id {marker_id}")
                markers[marker_id] = MarkerPlacement(marker_id, size, x, y, z, yaw)
        if not markers:
            raise ValueError(f"{map_file}: no markers found")
        return markers

    @property
    def ids(self) -> List[int]:
        return list(self._markers.keys())

    def __len__(self) -> int:
        return len(self._markers)

    def get_placement(self, marker_id: int) -> Optional[MarkerPlacement]:
        return self._markers.get(marker_id)

    @staticmethod
    def _local_object_points(size: float) -> np.ndarray:
        l = size / 2.0
        return np.array(
            [
                [-l, l, 0.0],
                [l, l, 0.0],
                [l, -l, 0.0],
                [-l, -l, 0.0],
            ]
        )

    def detect(self, frame):
        corners, ids, _ = self._detector.detectMarkers(frame)
        return corners, ids

    def estimate_pose(self, frame, corners=None, ids=None) -> Optional[MapPose]:
        if corners is None or ids is None:
            corners, ids = self.detect(frame)
        if ids is None:
            return None

        observations: List[MarkerObservation] = []
        for marker_corners, marker_id in zip(corners, ids.flatten()):
            marker_id = int(marker_id)
            placement = self._markers.get(marker_id)
            if placement is None:
                continue

            image_points = marker_corners.reshape(4, 2).astype(np.float64)
            object_points = self._local_object_points(placement.size)

            ok, rvec, tvec = cv2.solvePnP(
                object_points,
                image_points,
                self.camera_matrix,
                self.dist_coeffs,
                flags=self._solvepnp_flag,
            )
            if not ok:
                continue

            r_local_to_cam, _ = cv2.Rodrigues(rvec)
            t_local_to_cam = tvec.reshape(3)

            cam_in_local = -r_local_to_cam.T @ t_local_to_cam
            r_local_to_cam_inv = r_local_to_cam.T

            r_map = self._rotations[marker_id]
            cam_position_map = r_map @ cam_in_local + np.array([placement.x, placement.y, placement.z])
            cam_orientation_map = r_map @ r_local_to_cam_inv

            yaw = math.atan2(cam_orientation_map[1, 0], cam_orientation_map[0, 0]) + self.camera_yaw_offset

            weight = max(_polygon_area(image_points), self.min_weight)

            observations.append(
                MarkerObservation(
                    id=marker_id,
                    weight=weight,
                    x=float(cam_position_map[0]),
                    y=float(cam_position_map[1]),
                    z=float(cam_position_map[2]),
                    yaw=yaw,
                )
            )

        if not observations:
            return None

        weights = np.array([o.weight for o in observations])
        x = float(np.average([o.x for o in observations], weights=weights))
        y = float(np.average([o.y for o in observations], weights=weights))
        z = float(np.average([o.z for o in observations], weights=weights))
        yaw = _weighted_circular_mean(np.array([o.yaw for o in observations]), weights)

        return MapPose(x=x, y=y, z=z, yaw=yaw, n_markers=len(observations), markers=observations)

    def draw_debug(self, frame, pose: Optional[MapPose] = None, corners=None, ids=None):
        if corners is None or ids is None:
            corners, ids = self.detect(frame)
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)
        if pose is not None:
            text = f"x={pose.x:.2f} y={pose.y:.2f} z={pose.z:.2f} yaw={math.degrees(pose.yaw):.1f} n={pose.n_markers}"
            cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        return frame
