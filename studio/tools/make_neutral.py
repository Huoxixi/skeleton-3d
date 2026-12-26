# SPDX-License-Identifier: GPL-3.0-only
"""Build the neutral clothed studio mesh from CC0 HM08 core files, offline.

Run with the folder containing base.obj and the eight named target.gz files.
The optional --prefix matches locally archived names. Only numpy is required.
"""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path

import numpy as np


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def ramp(a, b, x):
    t = np.clip((x-a) / (b-a), 0, 1)
    return t*t*(3-2*t)


def load(directory, prefix):
    def get(name):
        path = directory / (prefix + name)
        print(hashlib.sha256(path.read_bytes()).hexdigest(), name)
        return path

    groups = defaultdict(list)
    xyz = []
    for line in get("base.obj").read_text("utf-8").splitlines():
        cols = line.split()
        if cols and cols[0] == "v":
            xyz.append([float(x) for x in cols[1:4]])
        if cols and cols[0] == "g":
            group = cols[1]
        if cols and cols[0] == "f":
            groups[group].append([int(x.split("/")[0])-1 for x in cols[1:]])

    xyz = np.array(xyz)
    for body_type in ("female", "male"):
        for shape, coefficient in (("asian", 1/6), ("african", 1/6),
                                   ("caucasian", 1/6), ("universal", .14)):
            suffix = "-maxmuscle-averageweight" if shape == "universal" else ""
            values = np.loadtxt(get(f"{shape}-{body_type}-young{suffix}.target.gz"))
            xyz[values[:, 0].astype(int)] += coefficient*values[:, 1:4]
    # No anatomy helpers or original rig. Keep only the external body and eye shells.
    quads = np.array(groups["body"] + groups["helper-l-eye"] + groups["helper-r-eye"])
    used, idx = np.unique(quads, return_inverse=True)
    xyz[:, 1] -= xyz[used, 1].min()
    xyz *= 1.74 / xyz[used, 1].max()
    refs = {key[6:]: xyz[np.unique(f)].mean(0) for key, f in groups.items()
            if key.startswith("joint-")}
    return xyz[used], idx.reshape(quads.shape), refs


def joint_tree(refs):
    names, positions, parents = [], [], []

    def add(name, parent, ref):
        names.append(name)
        parents.append(parent)
        positions.append(refs[ref] if isinstance(ref, str) else ref)

    def both(role, parent, landmark):
        for i, (side, key) in enumerate((("left", "l"), ("right", "r"))):
            add(side+"_"+role, parent[i], key+"-"+landmark)

    add("pelvis", -1, (refs["l-upper-leg"] + refs["r-upper-leg"]) * .5)
    both("hip", (0, 0), "upper-leg")
    add("spine1", 0, "spine-4")
    both("knee", (1, 2), "knee")
    add("spine2", 3, "spine-2")
    both("ankle", (4, 5), "ankle")
    add("spine3", 6, "spine-1")
    both("foot", (7, 8), "foot-1")
    add("neck", 9, "neck")
    both("collar", (9, 9), "clavicle")
    add("head", 12, "head")
    both("shoulder", (13, 14), "shoulder")
    both("elbow", (16, 17), "elbow")
    both("wrist", (18, 19), "hand")
    for i, (side, key) in enumerate((("left", "l"), ("right", "r"))):
        for digit, name in enumerate(("thumb", "index", "middle", "ring", "little"), 1):
            for link in range(1, 5):
                add(f"{side}_{name}{link}", 20+i if link == 1 else len(names)-1,
                    f"{key}-finger-{digit}-{link}")
    return names, np.array(positions), np.array(parents, dtype=np.int16)


def neighbors(quads, n):
    a = quads.ravel()
    b = np.roll(quads, 1, axis=1).ravel()
    rows, cols = np.r_[a, b], np.r_[b, a]
    counts = np.maximum(1, np.bincount(rows, minlength=n))[:, None]

    def average(values):
        out = np.zeros_like(values)
        np.add.at(out, rows, values[cols])
        return out/counts
    return average


def garment(vertices, average):
    # Shape the body surface into a smooth, continuous training suit. The
    # high neckline, sleeve cuff and short hems are raised in the same mesh.
    out = vertices.copy()
    x, y, z = out.T.copy()
    u = np.abs(x)
    center = 1-ramp(.144, .206, u)
    chest = center * ramp(.92, 1.02, y) * (1-ramp(1.33, 1.415, y))
    pelvis = center * ramp(.72, .85, y) * (1-ramp(.96, 1.032, y))
    for _ in range(5):
        delta = average(out)-out
        out += (.47*np.maximum(chest, pelvis))[:, None]*delta

    # Smooth cloth across the upper body, waist and hips instead of
    # conforming to localized features in the input geometry.
    x,y,z = out.T.copy()
    u = np.abs(x)
    forward = ramp(.026, .081, z)
    profile = np.interp(y, [.75,.83,.9,1.,1.08,1.16,1.255,1.32,1.39,1.45],
                        [.093,.123,.128,.124,.119,.12,.135,.129,.103,.066])
    width = np.interp(y, [.85,1.,1.115,1.29,1.41],[.20,.164,.14,.172,.195])
    front = (profile-.026)*np.sqrt(np.maximum(0, 1-(u/width)**2))+.026
    coeff = np.maximum(chest, pelvis*(1-ramp(.064, .13, u)))
    out[:, 2] += coeff * forward * (front - out[:, 2])
    back = (.021-.132*np.sqrt(np.maximum(0, 1-(u/.202)**2)))
    out[:, 2] += pelvis * (1-ramp(.03,.083,u)) * ramp(-.034,-.075,z) * (back-out[:, 2])
    for _ in range(6):
        out += (.34*np.maximum(chest,pelvis))[:,None]*(average(out)-out)

    suit = ramp(.650, .663, y)*(1-ramp(1.455,1.47,y))
    sleeves = ramp(.19,.235,u)*ramp(1.15,1.23,y)
    suit *= (1-ramp(.178,.231,u)) + ramp(.178,.231,u)*ramp(1.245,1.265,y)
    thickness = .005*suit
    for at, width, height in ((1.013,.018,.005), (.663,.015,.005),
                              (1.451,.009,.0025), (1.270,.01,.003)):
        band = sleeves if at == 1.270 else center
        thickness += band*height*np.exp(-((y-at)/width)**2)
    # Radial allowance on both separate legs and sleeves.
    origin = .116*ramp(.868, .728, y) + .268*sleeves
    normal = unit(np.column_stack((x-np.sign(x)*origin, np.zeros_like(y), z-.026)))
    out += normal * thickness[:,None]
    return out


def bind(v, j, average):
    x, y, z = v.T
    ax = np.abs(x)
    w = np.zeros((len(v), len(j)))
    # Begin at the axial skeleton, then split left and right limbs. Spatial
    # boundaries are local to the HM08 A-pose, never to the input footage.
    levels = [(0,.964), (3, 1.076), (6,1.227), (9,1.435), (12,1.536), (15,1.85)]
    remaining = np.ones(len(v))
    for bone, level in levels:
        width = .037 if bone in (9,12) else .084
        up = ramp(level-width, level+width, y)
        w[:,bone] = remaining*(1-up)
        remaining *= up

    for side in (0,1):
        on_side = (x > 0) if side == 0 else (x < 0)
        leg = ramp(.976, .788, y) * (on_side.astype(float)*ramp(.006,.053,ax)
               + .5*(1-ramp(.006,.053,ax))) * ramp(1.0, .729, y-ramp(.028,.105,ax)*.25)
        calf = ramp(.555,.434,y)
        foot = ramp(.126,.063,y)
        if side==0:
            bilateral = ramp(.976,.788,y)*ramp(1.0,.729,y-ramp(.028,.105,ax)*.25)
            w *= (1-bilateral[:,None])
        w[:,1+side] = leg*(1-calf)
        w[:,4+side] = leg*(calf-foot)
        w[:,7+side] = leg*foot

        shoulder, elbow, wrist = j[[16+side,18+side,20+side]]
        upper_axis = unit(elbow - shoulder)
        lower_axis = unit(wrist - elbow)
        arm = ramp(.143, .225, ax + np.clip(1.373-y, -.05,.09)*.33)
        arm *= ramp(.109,.180,ax) * ramp(.84,.91,y) * on_side
        arm *= np.maximum(ramp(.20,.246,ax),ramp(1.208,1.314,y))
        fore = ramp(-.047, .049, (v-elbow) @ unit(upper_axis+lower_axis))
        start = 22+20*side
        roots = j[start:start+20:4]
        palm_axis = unit(roots[1:].mean(0)-wrist)
        hand = ramp(-.031,.024, (v-wrist) @ unit(palm_axis+lower_axis))
        shoulder_mix = ramp(.071,.177,ax) * ramp(1.266,1.384,y) * on_side
        w[:,9] += w[:,12]*shoulder_mix
        w[:,12] *= 1-shoulder_mix
        w[:,13+side] = w[:,9]*shoulder_mix
        w[:,9] *= 1-shoulder_mix
        w *= 1-arm[:,None]
        w[:,16+side] = arm*(1-fore)
        w[:,18+side] = arm*fore*(1-hand)
        w[:,20+side] = arm*fore*hand
        # Compute distance to the actual three segments of each finger.
        # Attribute vertices to a single chain before blending along it.
        eligible = np.flatnonzero((arm*hand)>.75)
        points = v[eligible]
        dist = []
        for finger in range(5):
            bones = j[start+4*finger:start+4*finger+4]
            a, d = bones[:-1], np.diff(bones, axis=0)
            r = points[:,None] - a
            t = np.clip(np.sum(r*d,axis=2)/np.sum(d*d,axis=1), 0, 1)
            dist.append(np.linalg.norm(r-t[:,:,None]*d,axis=2).min(axis=1))
        closest = np.argmin(dist,axis=0)
        for finger in range(5):
            idx = eligible[closest==finger]
            base = start+4*finger
            a,b,c,d = j[base:base+4]
            axis = unit(d-a)
            share = w[idx,20+side].copy()
            t = ramp(-.011,.012, (v[idx]-a)@axis)
            w[idx,20+side] *= 1-t
            s = ramp(-.009,.009,(v[idx]-b)@axis)
            q = ramp(-.008,.008,(v[idx]-c)@axis)
            w[idx,base] = share*t*(1-s)
            w[idx,base+1] = share*t*s*(1-q)
            w[idx,base+2] = share*t*s*q
    # Diffuse along surface edges so touching fingertips or opposing legs
    # never exchange weights just because they are spatially close.
    blend = np.where((ax>.406)&(y<1.09), .15, np.where(y<.108,.06,.47))[:,None]
    for _ in range(4):
        w += blend*(average(w)-w)
    # The plantar surface is rigid relative to the ankle. This makes
    # support checks identical to the rendered sole, even during a turn.
    for side in (0,1):
        ids = (y < j[7+side,1]) & ((x>0) if side==0 else (x<0))
        w[ids] = 0
        w[ids,7+side] = 1
    ids = np.argsort(-w, axis=1)[:,:4]
    vals = np.take_along_axis(w, ids, axis=1)
    vals /= vals.sum(axis=1,keepdims=True)
    return ids.astype(np.uint8), vals.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--prefix", default="")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] /
                        "rig_assets" / "neutral.npz")
    args = parser.parse_args()
    v, q, refs = load(args.directory, args.prefix)
    names, rest, parents = joint_tree(refs)
    average = neighbors(q, len(v))
    v = garment(v, average)
    indices, weights = bind(v, rest, average)
    triangles = np.concatenate((q[:,[0,1,2]], q[:,[0,2,3]]))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.out, rest_vertices=v.astype(np.float32),
                        faces=triangles.astype(np.int32), rest_joints=rest.astype(np.float32),
                        skin_indices=indices, skin_weights=weights, names=np.array(names),
                        parents=parents)
    print(len(v), "vertices", len(triangles), "triangles", len(rest), "joints")


if __name__ == "__main__":
    main()
