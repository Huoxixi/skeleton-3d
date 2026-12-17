# SPDX-License-Identifier: GPL-3.0-only
"""Extract synchronized full-body, finger, expression and foot tracks locally."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import av
import cv2
import numpy as np

from .avatar_spatial import matrix_quat, quat_matrix
from .body_capture import NativeBody, fit_observation, neutral_rig, role_pose
from .live_avatar import LiveAvatarDecoder
from .motion_cli import COORDINATES, LANDMARKS, write_motion
from .native_dance_evidence import extract
from .native_dance_face import FaceModels, POINT_INDICES, face_animation
from .native_dance_foot_audit import source_context
from .native_dance_foot_tracks import observation_context, reconstruct
from .native_dance_ground import plan_support, sole_plant_weights, side_on_contact
from .native_dance_hands import pixel_hands, prepare_motion, refine_tracks
from .offline_avatar_sequence import decode_recorded_frame, stabilize_recorded_motion
from .recorded_hand_refinement import RecordedHandRefiner, stabilize_avatar_hand_spikes, bridge_observed_hand_gaps
from .tracking import RecordedPoseTracks


def pictures(path):
    with path.open("rb") as stream, av.open(stream) as movie:
        if not movie.streams.video:
            raise ValueError("No video stream")
        start = previous = None
        for frame in movie.decode(video=0):
            if frame.pts is None or frame.time_base is None or frame.rotation % 90:
                raise ValueError("Expected an upright or quarter-turn video with presentation timestamps")
            now = frame.pts * frame.time_base
            if previous is not None and now <= previous:
                raise ValueError("Timestamps must increase")
            previous = now
            if start is None:
                start = now
            image = np.rot90(frame.to_ndarray(format="bgr24"), frame.rotation // 90)
            yield float(now-start), np.ascontiguousarray(image)


def collect(path, models, native, review_limbs=False):
    if review_limbs:
        from .live_geometry import guard_live_geometry
        from .limb_recovery import checked_limb_chains, recover_rotated_legs
    restored = {}
    rows, estimates, times, raw, landmarks = [], [], [], [], []
    track = RecordedPoseTracks()
    details = {}
    last = None
    shot = 0
    cuts = []
    face = FaceModels(models/"face_landmarker.task")
    hand_model = models/"hand_landmarker.task"
    with ExitStack() as stack:
        if native:
            body = NativeBody(models)
        else:
            from .portable_body import PortableBody
            body = PortableBody(models, stack)
        hands = stack.enter_context(RecordedHandRefiner(hand_model))
        if hands.model is None:
            raise ValueError("Expected the verified Hand Landmarker task and LiteRT")
        for i, (t, image) in enumerate(pictures(path)):
            if not i:
                size = image.shape[1::-1]
            elif image.shape[1::-1] != size:
                raise ValueError("Variable frame dimensions")
            fitted, crop = fit_observation(image)
            tiny = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (24,24))
            cut = last is not None and cv2.absdiff(last, tiny).mean() > 35
            last = tiny
            if cut:
                shot += 1
                track = RecordedPoseTracks()
            cuts.append(cut)
            candidates, aux = body.observe(image, fitted, crop, round(t*1000))
            candidates = track.update(candidates, t)
            for candidate in candidates:
                candidate["track_id"] += shot * 1_000_000
            person = candidates[0] if len(candidates) == 1 else None
            pred = {"status":"unknown"}
            observed = None
            xy = np.empty((478,2))
            if person:
                screened = candidates
                if review_limbs:
                    screened, _ = guard_live_geometry(candidates, fitted.shape)
                    person = screened[0]
                    changes = checked_limb_chains(body, fitted, candidates[0], person)
                    changes += recover_rotated_legs(body, fitted, candidates[0], person)
                    if changes:
                        restored[str(i)] = sorted(set(changes))
                person = hands.refine(image, crop, candidates, screened, person, (640,480))
                details[i] = hands.avatar_hands
                pred = body.predict(fitted, person, aux)
                observed = face.observe(image, person, np.asarray(crop), landmark_xy=xy)
            raw.append(observed if observed is not None else [np.nan]*6)
            landmarks.append(xy[POINT_INDICES].round(6).tolist() if observed is not None else None)
            rows.append((person, []))
            estimates.append(pred)
            times.append(t)
        if len(times) < 3:
            raise ValueError("Use a continuous clip with at least three frames")
        fps = (len(times)-1)/times[-1]
        if not 1 <= fps <= 120 or np.max(np.abs(np.asarray(times)*fps-np.arange(len(times)))) > .15:
            raise ValueError("Full tracking requires constant frame rate, 1 to 120 FPS")
        info = dict(restored=restored, size=size, crop=crop, hand_model=hand_model)
        owners = [row["track_id"] if row else -1 for row,_ in rows]
        face_track = face_animation(raw, owners, cuts, fps)
        face_track["source_landmarks"] = dict(indices=POINT_INDICES, frames=landmarks, fps=fps,
                                             space="source-image-normalized-xy-top-left")
        return rows, estimates, details, times, fps, info, np.array(cuts), face_track


def body_motion(rows, estimates, details, times, fps):
    rig = neutral_rig()
    decoder = LiveAvatarDecoder(rig)
    subjects = [p for p,_ in rows]
    reference = [decode_recorded_frame(decoder, p, estimates[i], None, i, times[i], fps)
                 for i,p in enumerate(subjects)]
    solved, subjects, spans = stabilize_recorded_motion(
        subjects, estimates, reference, fps, decoder=LiveAvatarDecoder(rig))
    _, rest = rig.fk({})
    poses = [role_pose(p, pose, rig, rest, quat_matrix, matrix_quat, details.get(i))
             for i,(p,pose) in enumerate(zip(subjects,solved,strict=True))]
    if not any(poses):
        raise ValueError("No usable body pose. Keep the shoulders and hips in view.")
    audit = {"body_spans":len(spans), "body_frames":sum(map(bool,poses)),
             "spike_repairs":stabilize_avatar_hand_spikes(poses, rows, fps, details),
             "bridged_hands":bridge_observed_hand_gaps(poses, rows, fps)}
    return poses, audit


def unwarp(observed):
    feet = np.empty_like(observed["feet"])
    size = observed["size"]
    for i,(pair,params) in enumerate(zip(observed["feet"],observed["camera"])):
        x,y,scale,roll = params
        c,s = np.cos(roll), np.sin(roll)
        feet[i] = (pair-size*(.5+np.array([x,y])))/np.exp(scale) @ np.array([[c,-s],[s,c]]) + size*.5
    return feet


def frame_points(person, pred):
    points = dict.fromkeys(LANDMARKS)
    if person and pred["status"] == "current_model_estimate":
        p = np.asarray(pred["joints_3d_local"])
        for k,name in enumerate(("nose",None,None,"left_ear","right_ear","left_shoulder","right_shoulder",
                                 "left_elbow","right_elbow","left_wrist","right_wrist","left_hip","right_hip",
                                 "left_knee","right_knee","left_ankle","right_ankle")):
            if name and person["joint_eligibility"][k]:
                j = (0,1,2,3,4,5,6,7,8,62,41,9,10,11,12,13,14)[k]
                points[name] = p[j].tolist()
        for i,side in enumerate(("left","right")):
            if all(person["feet"][side]["joint_eligibility"]):
                points[side+"_heel"] = p[17+i*3].tolist()
                points[side+"_foot_index"] = p[15+i*3:17+i*3].mean(0).tolist()
    return points


def capture(path, models, output, native=False, review_limbs=False, review_data=False):
    if review_limbs and not native:
        raise ValueError("--review-limbs requires --native")
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    rows, estimates, details, times, fps, info, cuts, face = collect(path, models, native, review_limbs)
    poses, audit = body_motion(rows, estimates, details, times, fps)
    output.mkdir(parents=True)
    src = output/"performance.npz"
    def images():
        for i,(seconds,image) in enumerate(pictures(path)):
            if seconds != times[i] or image.shape[1::-1] != info["size"]:
                raise ValueError("The video changed during analysis")
            yield image
    extract(path, rows, info, src, frames=images())
    with np.load(src, allow_pickle=False) as archive:
        observed = dict(archive)
    cuts |= observed["cuts"]
    points, owners = pixel_hands(rows, info, info["size"])
    corrected, corroborated = refine_tracks(enumerate(images()), points, owners, np.flatnonzero(cuts))
    fingers = prepare_motion(poses, owners, corrected, fps)
    support = plan_support(poses, rows, fps)
    evidence = source_context(rows, poses, support, cuts)
    poses, support, foot_report = reconstruct(poses, support, observation_context(rows), cuts, fps)
    pair = sole_plant_weights(unwarp(observed), observed["shoe_axes"], observed["camera"],
                              evidence, observed["size"], fps)
    profile = side_on_contact(observed["shoe_axes"], observed["camera"], pair, observed["size"], fps)
    frames = []
    for i, (person,_) in enumerate(rows):
        support[i].update(pair_weight=float(pair[i]), profile=profile[i].tolist(),
                          seen=np.isfinite(observed["feet"][i]).all(axis=1).tolist())
        frames.append(dict(frame_id=i, source_seconds=times[i], joints=frame_points(person,estimates[i])))
    if review_limbs:
        audit["rechecked_joints"] = info["restored"]
    audit.update(hand_frames=[sum(side in p for p in details.values()) for side in ("left","right")],
                 corroborated_tips=int(np.isfinite(corroborated[...,0]).sum()),
                 measured_face=sum(face["observed"]), generated_blink_frames=sum(face["generated_blink"]),
                 two_crop_hands=int(np.isfinite(observed["digits"][:,:,0,0]).sum()),
                 double_support=int((pair>.5).sum()), flight_frames=sum(evidence["airborne"]))
    payload = dict(schema="skeleton-motion/v2",coordinates=COORDINATES, fps=fps, frames=frames,
                   source_size=info["size"], backend="rtmw-instanthmr" if native else "mediapipe",
                   poses=poses, native_hands=fingers, face=face, support=support,
                   foot_evidence=evidence, foot_continuity=foot_report, audit=audit)
    if review_data:
        fields = ("track_id", "box", "kpts_xy", "kpts_score", "joint_eligibility")
        samples = [({k: row[k] for k in fields} if row else None, []) for row,_ in rows]
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        write_motion(output/"review.json", dict(source_sha256=digest, rows=samples, poses=poses, fps=fps))
    write_motion(output/"motion.json", payload)
    print(json.dumps(dict(frames=len(rows),backend=payload["backend"],**audit), ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--native", action="store_true", help="use separately licensed RTMW and InstantHMR assets")
    parser.add_argument("--review-limbs", action="store_true", help="opt in to geometry checks and recovery on native input")
    parser.add_argument("--review-data", action="store_true", help="also save sensitive local 2D tracks for wrist and opening review")
    parser.add_argument("--out", type=Path, required=True, help="new directory for motion.json and performance.npz")
    args = parser.parse_args()
    try:
        capture(args.video, args.models, args.out, args.native, args.review_limbs, args.review_data)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Capture failed: {exc}\n")


if __name__ == "__main__":
    main()
