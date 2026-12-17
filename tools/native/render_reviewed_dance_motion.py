# SPDX-License-Identifier: GPL-3.0-only
"""Update reviewed time ranges of a solo dance, sharing the native output timebase."""
import argparse
import json
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from native_anon_performance_mesh import camera_axes
from native_dance_recoil import arm_solution, stable_support
from render_dance_subframes import prepare, preserve_subframe_contact


def spans(times, first, last, fps, tracks, cuts):
    valid = (tracks['owners']>=0) & np.isfinite(tracks['xy']).all(axis=(1,2))
    torso = tracks['xy'][:,5:7].mean(1)-tracks['xy'][:,11:13].mean(1)
    valid &= np.linalg.norm(torso,axis=1)>1.e-6
    reviewed = np.zeros(last-first+1,bool)
    if len(valid)!=len(reviewed) or len(cuts)!=len(reviewed):
        raise ValueError('The source tracks and stage must use the same frame sequence')
    for start,stop in times:
        if not 0<=start<=stop:
            raise ValueError('Review ranges must use increasing nonnegative times')
        lo = max(0,round(start*fps))
        hi = min(last-first+1,round(stop*fps)+1)
        reviewed[lo:hi] = True
    good = np.flatnonzero(reviewed & valid)
    if len(good):
        breaks = ((np.diff(good)!=1) | (np.diff(tracks['owners'][good])!=0) | cuts[good[1:]])
        for ids in np.split(good,np.flatnonzero(breaks)+1):
            if len(ids)>=7:
                yield ids+first


def apply_review(scene, rig, shoe, tracks, cuts, hand_ranges, body_ranges):
    first,last=scene.frame_start,scene.frame_end
    fps=scene.render.fps/scene.render.fps_base
    scene.frame_set(first)
    axes=camera_axes(scene.camera)
    active=np.zeros(last-first+1,bool)
    for span in spans(hand_ranges,first,last,fps,tracks,cuts):
        active[span-first] |= arm_solution(scene,rig,span,tracks,axes,fps)>1.e-8
    for span in spans(body_ranges,first,last,fps,tracks,cuts):
        active[span-first] |= stable_support(scene,rig,shoe,span,tracks,axes,fps)>1.e-8
    return active


def configure(scene, rig, shoe, args):
    with np.load(args.tracks) as source, np.load(args.evidence) as stage:
        active=apply_review(scene,rig,shoe,source,stage['cuts'],args.hands,args.body)
    first,last,_=prepare(scene,args.camera)
    ids=np.flatnonzero(active)
    if len(ids):
        preserve_subframe_contact(scene,max(first,first+int(ids[0])-4),
                                  min(last,first+int(ids[-1])+4),rig.parent,shoe)
    # Include the adjoining interpolation intervals, whose tangents depend on
    # their neighbours even when the key itself was left intact.
    guard=np.convolve(np.pad(active.astype(int),2),np.ones(5,dtype=int),'valid')>0
    samples=np.flatnonzero(np.repeat(guard,2))
    return first, samples


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rig',required=True)
    parser.add_argument('--shoe',required=True)
    parser.add_argument('--tracks',required=True,type=Path)
    parser.add_argument('--evidence',required=True,type=Path)
    parser.add_argument('--camera',required=True,type=Path)
    parser.add_argument('--hands',action='append',nargs=2,type=float,default=[])
    parser.add_argument('--body',action='append',nargs=2,type=float,default=[])
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    scene=bpy.context.scene
    first,samples=configure(scene,scene.objects[args.rig],scene.objects[args.shoe],args)
    folder=args.output.resolve()
    folder.mkdir(parents=True,exist_ok=False)
    (folder/'indices.json').write_text(json.dumps(samples.tolist()),encoding='utf8')
    print('DISPLAY SAMPLES',len(samples),flush=True)
    for run in np.split(samples,np.flatnonzero(np.diff(samples)!=1)+1):
        if len(run):
            scene.frame_start,scene.frame_end,scene.frame_step=2*first+int(run[0]),2*first+int(run[-1]),1
            scene.render.filepath=str(folder/'f')
            bpy.ops.render.render(animation=True)
