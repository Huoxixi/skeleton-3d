# SPDX-License-Identifier: GPL-3.0-only
"""Apply the accepted fingertip corrections to the selected recorder subject."""
import cv2
import numpy as np

from .finger_refinement import VERSION, contour_tips, extended_tip_candidates, fuse_local, palm_length, partial_palm_crop, softened
from .hands import qualified_hand
from .live_hand_direct import DirectHandLandmarks
from .live_hand_roi import hand_roi_pixel_domain, make_hand_roi, restore_hand_world


AVATAR_HAND_VERSION = 'recorded-current-hand21-v2'
PALM = (5, 9, 13, 17)


def avatar_hand_points(points, local, raw_world, roi, size, other_wrists):
    """Associate current model-relative geometry with the selected pixel hand."""
    scale = palm_length(points)
    if scale < 16 or not np.isfinite(raw_world).all():
        return None
    mismatch = np.linalg.norm(points - local, axis=1)
    # Wrist identity still belongs to the selected body. A second near-equivalent
    # wrist leaves the hand ambiguous even if MediaPipe reports high presence.
    if not mismatch[0] <= .35 * scale or any(
        np.linalg.norm(local[0] - other) - mismatch[0] < .20 * scale
        for other in other_wrists
    ):
        return None
    inside = (local >= 0).all(axis=1) & (local < size).all(axis=1)
    supported = inside & (mismatch <= max(5., .38 * scale))
    palm = [index for index in PALM if supported[index] and mismatch[index] <= .28 * scale]
    if not supported[0] or len(palm) < 2:
        return None
    world = restore_hand_world(raw_world, roi)
    world -= world[0]
    forward = world[palm].mean(axis=0)
    across = world[palm[0]] - world[palm[-1]]
    palm_area = np.linalg.norm(np.cross(forward, across))
    if palm_area < .2 * np.linalg.norm(forward) * np.linalg.norm(across) or palm_area < 1e-6:
        return None
    # A point can be an animation estimate only where both current image models
    # support it. Degenerate model segments break the anatomical chain.
    for start in range(1, 21, 4):
        connected = supported[start]
        for joint in range(start + 1, start + 4):
            connected &= supported[joint] and np.linalg.norm(world[joint] - world[joint - 1]) >= .002
            supported[joint] = connected
    if not any(supported[i + 1] for i in range(1, 21, 4)):
        return None
    return {'palm': palm, 'points': [p.round(5).tolist() if flag else None for p, flag in zip(world, supported)]}


def reframe_visible_hand(roi, points, valid):
    """Fit an edge crop to native pixels while keeping its supported hand inside."""
    size = np.asarray(roi['source_size'])
    limit = roi['model_size'] - 1.
    middle = np.full(2, limit / 2)
    affine = roi['model_to_source'].copy()
    half_span = limit / 2 * np.abs(affine[:, :2]).sum(axis=1)
    ratio = min(1., float(np.min((size - 1.002) / (2 * half_span))))
    if ratio < .65:
        return None
    # Preserve rotation and keep the scale wherever translation suffices.
    center = affine[:, :2] @ middle + affine[:, 2]
    affine[:, :2] *= ratio
    half_span *= ratio
    center = np.clip(center, half_span + .001, size - 1.001 - half_span)
    affine[:, 2] = center - affine[:, :2] @ middle
    inverse = cv2.invertAffineTransform(affine)
    observed = points[valid] @ inverse[:, :2].T + inverse[:, 2]
    if (observed < 4).any() or (observed > limit - 4).any():
        return None
    return {**roi, 'model_to_source': affine, 'source_to_model': inverse}


def recover_visible_avatar_hand(image, pixels, valid, wrist, other_wrists, model, on_reject=lambda reason: None):
    """Recheck a visible failed hand with different crops of the same native frame."""
    size = np.asarray(image.shape[1::-1])
    points = np.where(valid[:, None], pixels, np.nan)
    scale = palm_length(points)
    if model is None or valid.sum() < 17 or not valid[0] or scale < 18:
        on_reject('optical_points')
        return None
    if np.linalg.norm(points[0] - wrist) > .72 * scale:
        on_reject('optical_wrist')
        return None
    visible = pixels[valid]
    corner = visible.min(axis=0)
    width = np.ptp(visible, axis=0).max()
    if width < 28:
        on_reject('small_image')
        return None
    factor = 90 / width
    transform = np.column_stack((np.eye(2) * factor, 15 - corner * factor))
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    patch = cv2.warpAffine(grey, transform, (120, 120))
    hull = cv2.convexHull(np.rint((visible - corner) * factor + 15).astype(np.int32))
    mask = cv2.fillConvexPoly(np.zeros_like(patch), hull, 255)
    inside = cv2.erode(mask, np.ones((5, 5), dtype=np.uint8)) > 0
    # Only the hand interior votes; a sharp sleeve edge cannot rescue blur.
    if inside.sum() < 80 or np.percentile(np.abs(cv2.Laplacian(patch, cv2.CV_32F)[inside]), 90) < 5:
        on_reject('blurred_image')
        return None
    roi = make_hand_roi(pixels / size, *size, valid)
    if roi is None:
        roi = partial_palm_crop(pixels, valid, size)
        if roi is None:
            on_reject('roi')
            return None
        matrix = roi['model_to_source']
        roi['rotation'] = float(np.arctan2(matrix[1, 0], matrix[0, 0]))
        roi['center_pixels'] = matrix[:, :2] @ np.full(2, (roi['model_size'] - 1) * .5) + matrix[:, 2]
    middle = np.full(2, (roi['model_size'] - 1) * .5)
    guesses = []
    views = ((.84, -.09, -.22), (1.15, .09, .22), (1.0, -.09, .22), (1.0, .09, -.22))
    for factor, shift, turn in views:
        c, s = np.cos(turn), np.sin(turn)
        basis = roi['model_to_source'][:, :2] @ np.array(((c, -s), (s, c))) * factor
        center = roi['center_pixels'] + roi['model_to_source'][:, 0] * shift * roi['model_size']
        affine = np.column_stack((basis, center - basis @ middle))
        view = {**roi, 'model_to_source': affine, 'source_to_model': cv2.invertAffineTransform(affine),
                'rotation': roi['rotation'] + turn}
        if not hand_roi_pixel_domain(view)['complete_real_pixel_domain']:
            view = reframe_visible_hand(view, pixels, valid)
        if view is None:
            continue
        (landmarks, presence, _, world), _ = model.run_crop(image, view, border_mode=cv2.BORDER_CONSTANT)
        score = float(presence.item())
        if not np.isfinite(landmarks).all() or not score >= .55:
            continue
        xy = cv2.transform(landmarks.reshape(1, 21, 3)[:, :, :2].copy(), view['model_to_source'])[0]
        if np.linalg.norm(xy[0] - wrist) > .72 * scale:
            continue
        proposal = avatar_hand_points(points, xy, world, view, size, other_wrists)
        if proposal is None:
            continue
        supported = np.asarray([point is not None for point in proposal['points']])
        reprojection = np.linalg.norm(xy[supported] - points[supported], axis=1)
        good_tips = np.count_nonzero(supported[[4, 8, 12, 16, 20]])
        # One native crop can qualify by independently matching the complete
        # optical shape very closely; weaker crops must agree with a second view.
        if (score >= .85 and supported.sum() >= 19 and len(proposal['palm']) >= 3 and good_tips >= 4
                and np.percentile(reprojection, 80) <= .19 * scale):
            return proposal
        guesses.append((xy, proposal))
    if len(guesses) < 2:
        on_reject('missing_independent_support')
        return None
    (xy_a, a), (xy_b, b) = guesses[:2]
    shared = np.asarray([x is not None and y is not None for x, y in zip(a['points'], b['points'], strict=True)])
    palm = [i for i in PALM if shared[i] and i in a['palm'] and i in b['palm']]
    if shared.sum() < 15 or len(palm) < 3 or np.count_nonzero(shared[[4, 8, 12, 16, 20]]) < 2:
        on_reject('partial_agreement')
        return None
    world_a, world_b = (np.asarray([p for p, keep in zip(hand['points'], shared) if keep]) for hand in (a, b))
    palm_world = np.median(np.linalg.norm([a['points'][i] for i in palm], axis=1))
    if np.percentile(np.linalg.norm(xy_a[shared] - xy_b[shared], axis=1), 80) > .22 * scale:
        on_reject('crop_xy')
        return None
    if np.percentile(np.linalg.norm(world_a - world_b, axis=1), 80) > .24 * palm_world:
        on_reject('crop_world')
        return None
    recovered = iter(((world_a + world_b) * .5).round(5).tolist())
    return {'palm': palm, 'points': [next(recovered) if flag else None for flag in shared]}


def _isolated_avatar_hand_spike(hands, observations):
    current = hands[1]
    pixels = np.asarray([[point if point is not None else [np.nan, np.nan] for point in hand]
                         for hand in observations])
    if not np.isfinite(pixels[:, 0]).all():
        return None
    shared = np.isfinite(pixels).all(axis=(0, 2))
    available = [[point is not None for point in hand['points']] for hand in hands]
    shared &= np.all(available, axis=0)
    if shared.sum() < 8 or sum(shared[index] for index in current['palm']) < 2:
        return None
    pixels -= pixels[:, :1].copy()
    image_scale = palm_length(np.where(shared[:, None], pixels[1], np.nan))
    if image_scale < 16:
        return None
    track = pixels[:, shared]
    motion = np.linalg.norm(track[2] - track[0], axis=1)
    noise = np.linalg.norm(track[1] - (track[0] + track[2]) * .5, axis=1)
    if np.percentile(motion, 80) > .06 * image_scale or np.percentile(noise, 80) > .04 * image_scale:
        return None
    geometry = np.asarray([[point for point, keep in zip(hand['points'], shared, strict=True) if keep]
                           for hand in hands])
    world_scale = np.median(np.linalg.norm([current['points'][i] for i in current['palm'] if shared[i]], axis=1))
    midpoint = (geometry[0] + geometry[2]) * .5
    disagreement = np.linalg.norm(geometry[0] - geometry[2], axis=1)
    deviation = np.linalg.norm(geometry[1] - midpoint, axis=1)
    if np.percentile(disagreement, 80) > .08 * world_scale or np.percentile(deviation, 80) < .20 * world_scale:
        return None
    # Reconcile a current qualified 3D estimate. The point mask, trace, and
    # unsupported slots remain exactly as they were in the current image.
    points = list(current['points'])
    for index, value in zip(np.flatnonzero(shared), midpoint, strict=True):
        points[index] = value.round(5).tolist()
    return {**current, 'points': points}


def bridge_observed_hand_gaps(poses, rows, fps):
    """Reconstruct one skipped display frame while the 2D hand remains visible."""
    if fps < 20:
        return []
    poses_before = [pose.get('hands', {}) if pose else {} for pose in poses]
    changes = []
    for frame in range(1, len(poses) - 1):
        subjects = [row[0] for row in rows[frame - 1:frame + 2]]
        if not poses[frame] or not all(p and p.get('observed') for p in subjects):
            continue
        if len({p['track_id'] for p in subjects}) != 1:
            continue
        for side, wrist in (('left', 9), ('right', 10)):
            prev, current, following = [p.get(side) for p in poses_before[frame - 1:frame + 2]]
            if current or not prev or not following:
                continue
            observed = [subject.get('hands', {}).get(side) for subject in subjects]
            if not all(observed) or not all(h['joint_eligibility'][0] for h in observed):
                continue
            xy = np.asarray([h['kpts_xy'] for h in observed], dtype=float) * [640, 480]
            support = np.all([h['joint_eligibility'] for h in observed], axis=0)
            support &= np.asarray([a is not None and b is not None for a, b in
                                   zip(prev['points'], following['points'], strict=True)])
            palm = [i for i in PALM if support[i] and i in prev['palm'] and i in following['palm']]
            if support.sum() < 15 or len(palm) < 3 or not subjects[1]['joint_eligibility'][wrist]:
                continue
            for base in range(1, 21, 4):
                support[base:base + 4] = np.logical_and.accumulate(support[base:base + 4])
            if np.count_nonzero(support[[4, 8, 12, 16, 20]]) < 3:
                continue
            size = palm_length(np.where(support[:, None], xy[1], np.nan))
            arm_wrist = np.asarray(subjects[1]['kpts_xy'][wrist]) * [640, 480]
            other = 19 - wrist
            if size < 8 or np.linalg.norm(xy[1, 0] - arm_wrist) > .55 * size:
                continue
            if subjects[1]['joint_eligibility'][other]:
                competitor = np.asarray(subjects[1]['kpts_xy'][other]) * [640, 480]
                if np.linalg.norm(xy[1, 0] - competitor) < .8 * size:
                    continue
            if np.linalg.norm(xy[1, 0] - (xy[0, 0] + xy[2, 0]) * .5) > .19 * size:
                continue
            xy -= xy[:, :1].copy()
            if (np.percentile(np.linalg.norm(xy[0, support] - xy[2, support], axis=1), 80) > .24 * size or
                np.percentile(np.linalg.norm(xy[1, support] - (xy[0, support] + xy[2, support]) * .5, axis=1), 80)
                    > .13 * size):
                continue
            a, b = (np.asarray([v for v, keep in zip(hand['points'], support) if keep])
                    for hand in (prev, following))
            unit = np.median(np.linalg.norm([prev['points'][i] for i in palm], axis=1))
            if np.percentile(np.linalg.norm(a - b, axis=1), 80) > .24 * unit:
                continue
            points = iter(((a + b) * .5).round(5).tolist())
            hand = {'palm': palm, 'points': [next(points) if keep else None for keep in support]}
            poses[frame]['hands'] = {**poses_before[frame], **poses[frame].get('hands', {}), side: hand}
            changes.append({'frame': frame, 'side': side, 'points': int(support.sum())})
    return changes


def stabilize_avatar_hand_spikes(poses, rows, fps, source_hands):
    """Fix isolated current-only 3D hand spikes during optically steady motion."""
    if fps < 20:
        return []
    repairs = []
    original = [pose.get('hands', {}) if pose else {} for pose in poses]
    for index in range(1, len(poses) - 1):
        window = slice(index - 1, index + 2)
        observations = [subject for subject, _ in rows[window]]
        if not all(observations) or len({subject['track_id'] for subject in observations}) != 1:
            continue
        for side in ('left', 'right'):
            hands = [frame.get(side) for frame in original[window]]
            if not all(hands):
                continue
            # The approved 2D display may have fused the same image specialist
            # under test. Only its independent, pre-fusion RTMW positions vote.
            optical = [source_hands.get(frame, {}).get(side, {}).get('optical')
                       for frame in range(index - 1, index + 2)]
            if not all(optical):
                continue
            corrected = _isolated_avatar_hand_spike(hands, optical)
            if corrected is not None:
                poses[index]['hands'] = {**poses[index]['hands'], side: corrected}
                repairs.append({'frame': index, 'side': side})
    return repairs


def _native(xy, offset, scale):
    # Pixel-center inverse of the original observation fit.
    return (np.asarray(xy) - offset + .5) * scale - .5


def _body_anchors(rows, fit_size, offset, scale):
    return {
        str(row['track_id']): {
            str(joint): _native(np.asarray(row['kpts_xy'][joint]) * fit_size, offset, scale).round(4)
            for joint in (5, 6, 9, 10) if row['joint_eligibility'][joint]
        }
        for row in rows if row.get('observed', True)
    }


class RecordedHandRefiner:
    def __init__(self, model_path='hand_landmarker.task'):
        self.model = None
        self.refined_frames = 0
        self.restored_points = 0
        self.local_proposals = 0
        self.local_invocations = 0
        self.avatar_edge_invocations = 0
        self.avatar_edge_proposals = 0
        self.avatar_hands = {}
        try:
            self.model = DirectHandLandmarks(model_path=model_path)
        except (ImportError, OSError, RuntimeError, ValueError):
            self.mode = 'baseline_local_model_unavailable'
        else:
            self.mode = 'combined'

    def __enter__(self):
        return self

    def __exit__(self, *error):
        if self.model is not None:
            self.model.close()

    def summary(self):
        return {'version': VERSION, 'mode': self.mode, 'refined_frames': self.refined_frames,
                'restored_points': self.restored_points, 'local_proposals': self.local_proposals,
                'local_invocations': self.local_invocations}

    def _local_hand(self, image, points, valid, size):
        roi = make_hand_roi(points / size, *size, valid)
        if roi is None:
            roi = partial_palm_crop(points, valid, size)
            if roi is not None:
                # partial_palm_crop's two columns use the same rotated basis.
                roi['rotation'] = float(np.arctan2(roi['model_to_source'][1, 0],
                                                  roi['model_to_source'][0, 0]))
        if roi is None:
            return None
        edge = not hand_roi_pixel_domain(roi)['complete_real_pixel_domain']
        if edge:
            roi = reframe_visible_hand(roi, points, valid)
            if roi is None or not hand_roi_pixel_domain(roi)['complete_real_pixel_domain']:
                return None
        (landmarks, presence, _, world), _ = self.model.run_crop(image, roi, border_mode=cv2.BORDER_CONSTANT)
        self.avatar_edge_invocations += edge
        self.local_invocations += not edge
        presence = float(presence.item())
        if not np.isfinite(landmarks).all() or not np.isfinite(presence) or presence < .5:
            return None
        self.avatar_edge_proposals += edge
        self.local_proposals += not edge
        xy = landmarks.reshape(1, 21, 3)[:, :, :2].copy()
        native = cv2.transform(xy, roi['model_to_source'])[0].astype(float).round(3)
        return native, world, roi, edge

    def refine(self, image, crop, raw_rows, screened_rows, subject, fit_size):
        self.avatar_hands = {}
        if self.model is None or not subject.get('observed', True):
            return subject
        owner = subject['track_id']
        raw = next((row for row in raw_rows if row['track_id'] == owner), None)
        screened = next((row for row in screened_rows if row['track_id'] == owner), None)
        if raw is None or screened is None:
            return subject
        fit_size = np.asarray(fit_size)
        source_size = np.asarray(image.shape[1::-1])
        offset = np.asarray(crop[:2])
        scale = source_size / crop[2:]
        body = np.asarray(screened['kpts_xy']) * fit_size
        body_flags = screened['joint_eligibility']
        shoulder = np.linalg.norm(body[5] - body[6]) if body_flags[5] and body_flags[6] else 0.
        anchors = _body_anchors(screened_rows, fit_size, offset, scale)
        subject_hands = subject.get('hands', {})
        hands = {}
        blur = None
        for side, wrist in (('left', 9), ('right', 10)):
            hand = subject_hands.get(side)
            final = qualified_hand(hand, *fit_size)
            mid_hand = screened.get('hands', {}).get(side)
            mid = qualified_hand(mid_hand, *fit_size)
            raw_hand = raw.get('hands', {}).get(side)
            original = qualified_hand(raw_hand, *fit_size)
            if final is None or mid is None or original is None or not final[1][0] or not mid[1][0]:
                continue
            final_pixels, final_valid = final
            raw_pixels, raw_valid = original
            raw_xy = _native(np.asarray(raw_hand['kpts_xy']) * fit_size, offset, scale).round(4)
            mid_xy = _native(np.asarray(mid_hand['kpts_xy']) * fit_size, offset, scale).round(4)
            final_xy = _native(final_pixels, offset, scale).round(4)
            base = np.where(final_valid[:, None], final_xy, np.nan)
            radial = np.zeros(len(final_valid), dtype=bool)
            if body_flags[wrist] and shoulder >= 8 and np.linalg.norm(raw_pixels[0] - body[wrist]) <= .4 * shoulder:
                radial = ~mid[1] & (np.linalg.norm(raw_pixels - body[wrist], axis=1) > .9 * shoulder)
            points = [
                {'local_id': i, 'raw_xy': raw_xy[i] if raw_valid[i] else None,
                 'raw_response': raw_hand['kpts_score'][i],
                 'final_xy': final_xy[i] if final_valid[i] else None,
                 'reason': 'outside_body_wrist_radius' if radial[i] else 'other'}
                for i in range(len(final_valid))
            ]
            recovered = extended_tip_candidates({'person_id': owner, 'body_anchors': anchors,
                                                 'hands': {side: points}}, side, *source_size)
            restored = base.copy()
            for index, xy in recovered.items():
                restored[index] = xy
            local = self._local_hand(image, mid_xy, mid[1], source_size)
            candidate = local[0] if local is not None and not local[3] else None
            if blur is None:
                blur = softened(image)
            combined = contour_tips(blur, fuse_local(restored, candidate))
            changed = np.isfinite(combined).all(axis=1) & (
                ~final_valid | (np.linalg.norm(combined - base, axis=1) > 1e-6))
            fitted = ((combined + .5) / scale + offset - .5) / fit_size
            changed &= (fitted > 0).all(axis=1) & (fitted < 1).all(axis=1)
            own_wrist = anchors.get(str(owner), {}).get(str(wrist))
            if local is not None and own_wrist is not None:
                other_wrists = [xy for track, row in anchors.items() for joint, xy in row.items()
                                if joint in ('9', '10') and (track != str(owner) or joint != str(wrist))]
                if np.linalg.norm(combined[0] - own_wrist) <= .65 * palm_length(combined):
                    current = avatar_hand_points(np.where((final_valid | changed)[:, None],
                                                          combined, np.nan), *local[:3], source_size, other_wrists)
                    if current is not None:
                        current['optical'] = [point.round(3).tolist() if np.isfinite(point).all() else None
                                              for point in restored]
                        self.avatar_hands[side] = current
            if changed.any():
                coordinates = np.asarray(hand['kpts_xy']).copy()
                coordinates[changed] = fitted[changed]
                hands[side] = {**hand, 'kpts_xy': coordinates.tolist(),
                               'joint_eligibility': (final_valid | changed).tolist()}
                self.restored_points += int((changed & ~final_valid).sum())
        if not hands:
            return subject
        self.refined_frames += 1
        return {**subject, 'hands': {**subject_hands, **hands}}
