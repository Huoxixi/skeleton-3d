"""Articulated forefoot for the Studio neutral rig, in metres, Y up.

Estimate a supporting forefoot hinge, not per-toe tracking. Both toe joints
already exist in the animation formats. Bind the distal surface to them.
"""
import numpy as np


def _ease(x):
    t = np.clip(x, 0., 1.)
    return t*t*(3.-2.*t)


def bind(data):
    points, rest = data['rest_vertices'], data['rest_joints']
    ids, weights = data['skin_indices'], data['skin_weights']
    for side in range(2):
        ankle, joint = 7+side, 10+side
        # Keep a smooth flex zone through the ball of the foot. Only change
        # the rigid ankle patch, never shin or overlapping hand vertices.
        sel = ((ids[:, 0] == ankle) & (weights[:, 0] > .999999)
               & (points[:, 2] > rest[joint, 2]-.022))
        w = _ease((points[sel, 2]-rest[joint, 2]+.022)/.044)
        ids[sel, 1] = joint
        weights[sel, 0], weights[sel, 1] = 1-w, w


def articulate(motion, perf, evidence, rot, heels, toes, floor):
    # Plant the distal pad while the heel rises. Avoid interpreting a
    # high swinging foot, image slope alone or a jump as toe support.
    foot = rot[:, 7:9]
    observed = evidence['sole_observed']
    blocked = (evidence['flight_evidence'] | np.asarray(motion['foot_evidence']['airborne'],bool)
               | np.array([s['lift_pixels'] > 0 for s in motion['support']]))
    toe_y = toes[..., 1]-floor[:, None]
    heel_up = heels[..., 1]-toes[..., 1]
    pitch = np.arctan2(-foot[..., 1, 2], foot[..., 1, 1])
    use = (observed & ~blocked[:, None] & (foot[..., 1, 1] > .46)
           & (pitch > .035) & (heel_up > .009))
    w = _ease((.047-toe_y)/.041)*_ease((heel_up-.009)/.026)
    # If the camera has clearly observed an upward pointing toe, do not
    # add heel raise. The shoe axis is toe centre minus heel, image Y down.
    axis = np.asarray(perf['shoe_axes'],float)
    length = np.linalg.norm(axis,axis=-1)
    use &= (axis[..., 1] > -.12*length) & (length > 1.)
    angle = np.where(use, np.minimum(.58, pitch*.87)*w, 0.)
    # Segment-local filtering with zero outside a supported interval.
    cuts = evidence['support_cuts'][1:]
    valid_pair = use[1:] & use[:-1] & ~cuts[:, None]
    gain = min(.32, .23*float(motion['fps'])/30)
    transfer = np.diff(angle,axis=0)*valid_pair*gain
    angle[:-1] += transfer
    angle[1:] -= transfer
    angle = np.minimum(angle, np.maximum(0., pitch))
    # Negative local rotation around X raises +Z relative to the rear foot.
    c,s = np.cos(angle), np.sin(angle)
    bend = np.zeros_like(foot)
    bend[...,0,0] = 1.
    bend[...,1,1] = bend[...,2,2] = c
    bend[...,1,2], bend[...,2,1] = s,-s
    rot[:,10:12] = foot @ bend
    return angle.astype(np.float32)
