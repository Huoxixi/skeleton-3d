# SPDX-License-Identifier: GPL-3.0-only
"""Image observations exchanged by pose producers and downstream consumers."""
from math import isfinite

SCHEMA = "pose-observation/v1"
JOINTS = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
)
COORDINATES = "image-pixels-x-right-y-down"
TIMING = "source-video"


def validate_frame(frame):
    """Check the wire format. Unknown coordinates stay null across consumers."""
    if not isinstance(frame, dict) or frame.keys() != {
        "schema", "frame_id", "source_seconds", "clock", "image_size",
        "coordinates", "provenance", "people",
    }:
        raise ValueError("Invalid observation frame")
    if (frame["schema"] != SCHEMA or frame["coordinates"] != COORDINATES
            or frame["clock"] != TIMING):
        raise ValueError("Unsupported observation convention")
    if type(frame["frame_id"]) is not int or not 0 <= frame["frame_id"] < 2**53:
        raise ValueError("Invalid source frame number")
    timestamp = frame["source_seconds"]
    if type(timestamp) not in (int, float) or not isfinite(timestamp) or timestamp < 0:
        raise ValueError("Invalid source timestamp")
    size = frame["image_size"]
    if not isinstance(size, list) or len(size) != 2 or any(type(n) is not int or n < 1 for n in size):
        raise ValueError("Invalid image width/height")
    provenance = frame["provenance"]
    if (not isinstance(provenance, dict) or provenance.keys() != {"model", "parameters_sha256", "exporter_sha256"}
            or not isinstance(provenance["model"], str) or not 0 < len(provenance["model"]) <= 128):
        raise ValueError("Missing observation provenance")
    for digest in (provenance["parameters_sha256"], provenance["exporter_sha256"]):
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Invalid provenance digest")
    people = frame["people"]
    if not isinstance(people, list):
        raise ValueError("Invalid people list")
    seen = set()
    for person in people:
        if not isinstance(person, dict) or person.keys() != {"track_id", "joints"}:
            raise ValueError("Invalid person")
        track = person["track_id"]
        if not isinstance(track, str) or not track or len(track) > 64 or track in seen:
            raise ValueError("Invalid or duplicate track ID")
        seen.add(track)
        joints = person["joints"]
        if not isinstance(joints, dict) or joints.keys() != set(JOINTS):
            raise ValueError("Expected the COCO-17 joint vocabulary")
        for point in joints.values():
            if point is None:
                continue
            if not isinstance(point, dict) or point.keys() != {"xy", "score", "kind", "eligible"}:
                raise ValueError("Invalid joint")
            if point["kind"] not in ("observed", "derived", "interpolated") or type(point["eligible"]) is not bool:
                raise ValueError("Invalid joint evidence")
            xy, score = point["xy"], point["score"]
            if not isinstance(xy, list) or len(xy) != 2 or any(type(v) not in (int, float) or not isfinite(v) for v in xy):
                raise ValueError("Invalid pixel coordinates")
            if type(score) not in (int, float) or not isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Invalid joint score")
            if point["eligible"] and (point["kind"] != "observed" or any(not 0 <= v < n for v, n in zip(xy, size))):
                raise ValueError("Qualified joints must be observed and inside the image")
    return frame
