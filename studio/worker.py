# SPDX-License-Identifier: GPL-3.0-only
"""One isolated, cancellable Skeleton 3D conversion. No sockets or model downloads."""
from pathlib import Path
import argparse
import json
import os
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))
from studio_paths import MODELS, missing_models, use_engine

use_engine()


def event(**payload):
    print('@studio ' + json.dumps(payload, ensure_ascii=True, allow_nan=False), flush=True)


def run(source, output, native=True, recovery=False, limit=False):
    import psutil
    proc = psutil.Process()
    start = time.perf_counter()
    if limit:
        cpus = proc.cpu_affinity()
        proc.cpu_affinity(cpus[:min(4, len(cpus))])
    for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
        os.environ[key]='1'
    from privacy_skeleton import capture
    import av
    import cv2
    import numpy as np
    cv2.setNumThreads(1)
    source, output = Path(source).resolve(), Path(output).resolve()
    if not source.is_file() or output.exists():
        raise ValueError('Check the video path and choose an unused output folder.')
    absent = missing_models(native)
    if absent:
        raise FileNotFoundError(f"Missing models in {MODELS}: {', '.join(absent)}")
    with av.open(str(source)) as container:
        if not container.streams.video:
            raise ValueError('No video stream')
        video = container.streams.video[0]
        count = int(video.frames or 0)
        if not count and video.duration and video.average_rate:
            count = round(float(video.duration * video.time_base * video.average_rate))
        pixels = video.width * video.height
    pictures = capture.pictures
    phases = ['Body / hands / face', 'Camera / feet', 'Finger refinement']
    starts = [0, 77, 91, 98]
    passes=[]
    grip = None
    pipeline = None
    original_collect = capture.collect
    original_extract = capture.extract
    # Reserve room for Studio and the OS. Bound the number of images in
    # flight by source size. Eco and Lite retain the original serial route.
    if native and not limit and os.getenv('SK3D_SERIAL') != '1':
        budget = psutil.virtual_memory().available // 2
        per_lane = (130 << 20) + 4 * pixels * 3
        workers = min(10, len(proc.cpu_affinity()) - 2, (budget - (900 << 20)) // per_lane)
    else:
        workers = 0
    if workers >= 4:
        from capture_parallel import NativePipeline
        pipeline = NativePipeline(workers)
        capture.collect = pipeline.collect
        capture.extract = pipeline.extract
    def progress(path):
        nonlocal grip
        index = len(passes)
        passes.append(0)
        last = 0
        # Reuse the third decode. The body and the original hand detections
        # are available. Recheck the two wrists from the original pixels.
        if native and index==2:
            from hand_detail import GripViews
            with np.load(output/'performance.npz',allow_pickle=False) as f:
                grip=GripViews(np.asarray(hands),f['photo'],subjects,MODELS)
        frames = pictures(path)
        if index==2 and pipeline is not None:
            frames = pipeline.wrists(frames, grip, MODELS)
        for i, pair in enumerate(frames):
            if index==2 and grip is not None and pipeline is None:
                grip.observe(i,pair[1])
            now = time.perf_counter()
            if now-last > .32:
                event(phase=phases[index], frame=i+1, total=count, elapsed=round(now-start,2),
                      percent=int(starts[index] + (starts[index+1]-starts[index])*min(1,i/max(1,count))),
                      rss=proc.memory_info().rss)
                last = now
            passes[index] += 1
            yield pair
    # The native estimator already computes both hands in its 70 joints.
    # Keep these before the body's 17-point review projection discards them.
    # Each group is tip-first followed by the wrist. Standardise to wrist,
    # thumb through little finger, proximal to distal. Lite has no such points.
    original_body_motion = capture.body_motion
    hands = []
    subjects = []
    def retain_hands(rows, estimates, *args, **kwargs):
        for (person, _), pred in zip(rows, estimates, strict=True):
            subjects.append(person)
            pair = np.full((2,21,3), np.nan, dtype=np.float32)
            if person and pred.get('status') == 'current_model_estimate':
                xyz = np.asarray(pred['joints_3d_local'])
                for side, wrist in enumerate((62,41)):
                    if not person['joint_eligibility'][9+side]:
                        continue
                    pair[side,0] = 0.
                    fingers = xyz[wrist-20:wrist].reshape(5,4,3)[:,::-1]
                    pair[side,1:] = fingers.reshape(20,3) - xyz[wrist]
            hands.append(pair)
        return original_body_motion(rows, estimates, *args, **kwargs)
    capture.pictures = progress
    if native:
        capture.body_motion = retain_hands
    try:
        capture.capture(source, MODELS, output, native, recovery, True)
    finally:
        capture.collect = original_collect
        capture.extract = original_extract
        capture.pictures = pictures
        capture.body_motion = original_body_motion
    if native:
        if len(hands) != passes[0]:
            raise RuntimeError('Hand and video timestamps differ')
        path = output/'performance.npz'
        with np.load(path, allow_pickle=False) as f:
            arrays = dict(f)
        with (output/'performance.tmp').open('wb') as stream:
            np.savez_compressed(stream, **arrays, hmr_digits=np.asarray(hands),
                                grip_views=grip.views,wrist_views=grip.wrist_views,
                                wrist_world=grip.wrist_world)
        (output/'performance.tmp').replace(path)
    end = time.perf_counter()
    info = proc.memory_info()
    cpu = proc.cpu_times()
    if len(passes)!=3 or len(set(passes))!=1:
        raise RuntimeError('Inconsistent frame counts')
    motion = json.loads((output/'motion.json').read_text(encoding='utf-8'))
    n=len(motion['frames'])
    profile=dict(schema='skeleton-studio/1', source=str(source), backend=motion['backend'],
                 recovery=recovery, frames=n, fps=motion['fps'], seconds=n/motion['fps'],
                 size=motion['source_size'], elapsed=end-start, conversion_fps=n/(end-start),
                 peak_working_set=info.peak_wset, peak_commit=info.peak_pagefile,
                 cpu_seconds=cpu.user+cpu.system, logical_processors=len(proc.cpu_affinity()),
                 audit=motion['audit'], passes=passes)
    if pipeline is not None:
        profile.update(frame_workers=pipeline.workers, stage_seconds=pipeline.seconds,
                       filtered_frames=pipeline.skipped)
    (output/'take.json').write_text(json.dumps(profile,indent=2,ensure_ascii=False),encoding='utf-8')
    event(phase='Complete', percent=100, profile=profile)


if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('source')
    ap.add_argument('output')
    ap.add_argument('--lite',action='store_true')
    ap.add_argument('--review-limbs',action='store_true')
    ap.add_argument('--eco',action='store_true')
    args=ap.parse_args()
    try:
        run(args.source,args.output,not args.lite,args.review_limbs,args.eco)
    except Exception as exc:
        traceback.print_exc()
        event(error=str(exc))
        raise SystemExit(1)
