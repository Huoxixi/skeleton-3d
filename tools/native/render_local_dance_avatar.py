# SPDX-License-Identifier: GPL-3.0-only
"""Render a local character in Blender with its native toon materials and cloth."""
import json
import math
from pathlib import Path
import statistics
import sys

import bpy
from mathutils import Matrix, Quaternion, Vector

BASIS = Quaternion((1, 0, 0), math.pi / 2)
WARMUP = 12
BODY = {'hips': '腰', 'spine': '上半身', 'chest': '上半身2', 'neck': '首', 'head': '頭'}
LIMBS = {'UpperArm': '腕', 'LowerArm': 'ひじ', 'Hand': '手首',
         'UpperLeg': '足', 'LowerLeg': 'ひざ', 'Foot': '足首', 'Toes': '足先EX'}
TIPS = {'UpperArm': 'LowerArm', 'LowerArm': 'Hand',
        'UpperLeg': 'LowerLeg', 'LowerLeg': 'Foot', 'Foot': 'Toes'}
DIGITS = ('親指', '人指', '中指', '薬指', '小指')
PARTS = {
    'saki': ('saki mmd', 'clo.005', 'saki_peng', 'saki_body', 'clo.002'),
    'anon': ('ano mmd', 'ano_dress xiaban', 'pengzhuang', 'ano_body.001', 'ano_shoes'),
    'mutsumi': ('mutsmi mmd', 'dress', 'peng', 'body.003', 'clothes'),
}


def mesh_min_z(obj):
    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return min((mesh.matrix_world @ vertex.co).z for vertex in mesh.data.vertices)


def aim(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat('-Z', 'Y').to_euler()


def setup_stage(scene, height, center, span, target_z=None):
    for obj in scene.objects:
        if obj.type in {'LIGHT', 'CAMERA'} or (obj.type == 'MESH' and
                not any(m.type in {'ARMATURE', 'COLLISION'} for m in obj.modifiers)):
            obj.hide_render = True
    scene.use_nodes = False
    scene.render.engine = 'BLENDER_EEVEE'
    scene.render.film_transparent = False
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0
    world = scene.world = bpy.data.worlds.new('Dance studio')
    world.use_nodes = True
    background = next(n for n in world.node_tree.nodes if n.type == 'BACKGROUND')
    background.inputs['Color'].default_value = (.10, .15, .23, 1)
    background.inputs['Strength'].default_value = .65
    for name, offset, energy, color in [
        ('Key', (-.85, -1.6, 2.1), 2400, (1, .95, .90)),
        ('Fill', (.85, -1.15, 1.4), 760, (.79, .89, 1)),
        ('Rim', (.5, 1, 1.65), 1150, (.82, .89, 1)),
    ]:
        light = bpy.data.lights.new(name, 'AREA')
        light.energy, light.size, light.color = energy * (height / 6)**2, height * .45, color
        obj = bpy.data.objects.new(name, light)
        scene.collection.objects.link(obj)
        obj.location = Vector(offset) * height
        aim(obj, (0, 0, height * .52))
    data = bpy.data.cameras.new('Dance camera')
    camera = scene.camera = bpy.data.objects.new('Dance camera', data)
    scene.collection.objects.link(camera)
    data.type, data.ortho_scale = 'ORTHO', span
    target_z = height * .49 if target_z is None else target_z
    camera.location = (center, -3.1 * height, target_z + height * .34)
    aim(camera, (center, 0, target_z))
    surface = bpy.data.materials.new('Studio floor')
    surface.use_nodes = True
    graph = surface.node_tree
    material = next(node for node in graph.nodes if node.type == 'BSDF_PRINCIPLED')
    material.inputs['Roughness'].default_value = .89
    material.inputs['Emission Color'].default_value = (.025, .045, .07, 1)
    material.inputs['Emission Strength'].default_value = .25
    texture = graph.nodes.new('ShaderNodeTexCoord')
    coordinates = graph.nodes.new('ShaderNodeSeparateXYZ')
    graph.links.new(texture.outputs['Object'], coordinates.inputs[0])
    grid_lines = []
    for axis in ('X', 'Y'):
        repeat = graph.nodes.new('ShaderNodeMath')
        repeat.operation = 'PINGPONG'
        repeat.inputs[1].default_value = height * .085
        graph.links.new(coordinates.outputs[axis], repeat.inputs[0])
        line = graph.nodes.new('ShaderNodeMath')
        line.operation = 'LESS_THAN'
        line.inputs[1].default_value = height * .0011
        graph.links.new(repeat.outputs[0], line.inputs[0])
        grid_lines.append(line)
    grid = graph.nodes.new('ShaderNodeMath')
    grid.operation = 'MAXIMUM'
    for index, line in enumerate(grid_lines):
        graph.links.new(line.outputs[0], grid.inputs[index])
    colors = graph.nodes.new('ShaderNodeMixRGB')
    colors.inputs[1].default_value = (.08, .12, .18, 1)
    colors.inputs[2].default_value = (.16, .22, .29, 1)
    graph.links.new(grid.outputs[0], colors.inputs[0])
    graph.links.new(colors.outputs[0], material.inputs['Base Color'])
    bpy.ops.mesh.primitive_plane_add(size=height * 24, location=(0, 0, 0))
    floor = bpy.context.object
    floor.name = 'Dance floor'
    floor.data.materials.append(surface)
    floor.modifiers.new('Floor collision', 'COLLISION')


def clear_cache(cache, end):
    if cache.is_baked:
        with bpy.context.temp_override(point_cache=cache):
            bpy.ops.ptcache.free_bake()
    cache.frame_start, cache.frame_end, cache.frame_step = 1, end, 1


def smooth(x):
    x = min(1., max(0., x))
    return x * x * (3 - 2 * x)


def weight_skirt(skirt, rig, pin, height):
    waist = (rig.matrix_world @ rig.data.bones['足.L'].head_local).z
    bottom = min((skirt.matrix_world @ v.co).z for v in skirt.data.vertices)
    names = ('上半身', '腰', '足.L', '足.R')
    groups = [skirt.vertex_groups.get(name) or skirt.vertex_groups.new(name=name) for name in names]
    clearance = skirt.vertex_groups.new(name='Skirt clearance below waist')
    deform = {g.index: g for g in skirt.vertex_groups if g.name in rig.data.bones}
    for vertex in skirt.data.vertices:
        pos = skirt.matrix_world @ vertex.co
        entries = {w.group: w.weight for w in vertex.groups}
        top = entries.get(pin.index, 0)
        clearance.add([vertex.index], 1 - top, 'REPLACE')
        body = max(top, smooth((pos.z - waist) / (height * .085)))
        leg = smooth((waist + .016 * height - pos.z) / max(.03 * height, waist + .016 * height - bottom)) * .92
        left = smooth(pos.x / (.10 * height) + .5)
        for index in entries.keys() & deform.keys():
            deform[index].remove([vertex.index])
        weights = (body, (1 - body) * (1 - leg), (1 - body) * leg * left, (1 - body) * leg * (1 - left))
        for group, value in zip(groups, weights):
            if value > 1e-6:
                group.add([vertex.index], value, 'REPLACE')
    return clearance


def make_invisible(obj, material):
    obj.hide_set(False)
    obj.hide_viewport = obj.hide_render = False
    obj.display_type = 'WIRE'
    obj.data.materials.clear()
    obj.data.materials.append(material)


def dress_for_motion(scene, rig, skirt, collider, body, height, end):
    cloth = next(mod for mod in skirt.modifiers if mod.type == 'CLOTH')
    clear_cache(cloth.point_cache, end)
    cloth.point_cache.use_disk_cache = False
    pin = skirt.vertex_groups[cloth.settings.vertex_group_mass]
    clearance = weight_skirt(skirt, rig, pin, height)
    skirt.hide_set(False)
    skirt.hide_render = False
    material = bpy.data.materials.new('Invisible collision surfaces')
    material.use_nodes = True
    nodes = material.node_tree.nodes
    nodes.clear()
    transparent = nodes.new('ShaderNodeBsdfTransparent')
    output = nodes.new('ShaderNodeOutputMaterial')
    material.node_tree.links.new(transparent.outputs[0], output.inputs['Surface'])
    make_invisible(collider, material)
    collider.collision.thickness_outer = height * .0065
    cloth.settings.quality = 8
    cloth.settings.use_dynamic_mesh = True
    cloth.collision_settings.use_collision = cloth.collision_settings.use_self_collision = True
    cloth.collision_settings.collision_quality = 6
    cloth.collision_settings.distance_min = height * .0075
    cloth.collision_settings.self_distance_min = height * .003
    for modifier in skirt.modifiers:
        if modifier.type == 'SUBSURF':
            modifier.render_levels = modifier.levels
    skin = body.copy()
    skin.data = body.data.copy()
    skin.name = 'Skin clearance reference'
    scene.collection.objects.link(skin)
    for modifier in list(skin.modifiers):
        if modifier.type not in {'MIRROR', 'ARMATURE'}:
            skin.modifiers.remove(modifier)
    make_invisible(skin, material)
    modifier = skirt.modifiers.new('Skin clearance after cloth', 'SHRINKWRAP')
    modifier.target = skin
    modifier.wrap_method = 'NEAREST_SURFACEPOINT'
    modifier.wrap_mode = 'OUTSIDE'
    modifier.offset = height * .011
    modifier.vertex_group = clearance.name
    outline = next((i for i, m in enumerate(skirt.modifiers) if m.type == 'SOLIDIFY'), len(skirt.modifiers) - 1)
    skirt.modifiers.move(len(skirt.modifiers) - 1, outline)
    return cloth


def rest_hand_basis(rig, suffix):
    points = [rig.data.bones.get(f'{name}１.{suffix}') for name in DIGITS[1:]]
    wrist = rig.data.bones.get(f'手首.{suffix}')
    if wrist is None or not all(points):
        return None
    base = [bone.head_local for bone in points]
    across = (base[0]-base[-1]).normalized()
    forward = sum(base, Vector()) / len(base) - wrist.head_local
    along = (forward - across * forward.dot(across)).normalized()
    return Matrix((across, along, across.cross(along))).transposed().to_quaternion()


def keyframes(rig, shoe, poses, support, height, native_hands=None):
    names = dict(BODY)
    ends = {}
    for side, suffix in [('left', '.L'), ('right', '.R')]:
        names.update({side + role: bone + suffix for role, bone in LIMBS.items()})
        ends.update({side + role: side + end for role, end in TIPS.items()})
    fingers = {}
    for side, suffix in [('left', '.L'), ('right', '.R')]:
        for digit, prefix in enumerate(DIGITS):
            for joint, number in enumerate('０１２' if digit == 0 else '１２３'):
                bone = prefix + number + suffix
                if bone in rig.pose.bones:
                    fingers[bone] = (side, 1 + digit * 4 + joint, prefix, suffix, joint)
    names = {role: name for role, name in names.items() if name in rig.pose.bones}
    wired = {name: role for role, name in names.items()}
    chain = set(wired) | set(fingers)
    for name in tuple(chain):
        bone = rig.data.bones[name]
        while bone.parent:
            bone = bone.parent
            chain.add(bone.name)
    ordered = [b for b in rig.data.bones if b.name in chain]
    matrices = {b.name: b.parent.matrix_local.inverted() @ b.matrix_local
                if b.parent else b.matrix_local.copy() for b in ordered}
    axes = {role: (rig.data.bones[names[end]].head_local - rig.data.bones[names[role]].head_local).normalized()
            for role, end in ends.items() if role in names and end in names}
    neutral_location = rig.location.copy()
    rig.animation_data_clear()
    for bone in ordered:
        pb = rig.pose.bones[bone.name]
        pb.matrix_basis.identity()
        if bone.name in wired or bone.name in fingers or bone.name.startswith('腰キャンセル'):
            for constraint in pb.constraints:
                constraint.mute = True
        pb.rotation_mode = 'QUATERNION'
    available = [pose for pose in poses if pose]
    center = statistics.median(pose['center'][0] for pose in available)
    torso = statistics.median([p['torso'] for p in available if p.get('torso') and p['torso'] > 14] or [105])
    scale = height * .27 / torso
    previous = {}
    wrist_offsets = {}
    rest_palms = {side: rest_hand_basis(rig, suffix) for side, suffix in [('left','L'), ('right','R')]}
    current = available[0]
    bounds = [math.inf, -math.inf, math.inf, -math.inf]
    for index, (pose, contact) in enumerate(zip(poses, support, strict=True)):
        current = pose or current
        frame = WARMUP + index + 1
        posed = {}
        hand_directions = {}
        native = native_hands[index] if native_hands is not None else {}
        displayed_palms = {}
        for side, hand in (current.get('hands', {}).items() if native_hands is None else ()):
            values = hand.get('points', [])
            if len(values) == 21 and len(hand.get('palm', ())) >= 2:
                points = [BASIS @ Vector((v[0], -v[1], -v[2])) if v is not None else None for v in values]
                hand_directions[side] = {
                    i: (points[i+1] - points[i]).normalized() for i in range(1, 20)
                    if points[i] is not None and points[i+1] is not None
                    and (points[i+1] - points[i]).length_squared > 1e-8}
        for bone in ordered:
            name = bone.name
            base = posed[bone.parent.name] @ matrices[name] if bone.parent else matrices[name]
            role = wired.get(name)
            finger = fingers.get(name)
            if role is None and finger is None:
                posed[name] = base
                continue
            target = current['rotations'].get(role)
            value = Quaternion()
            if target or (native_hands is not None and role and role.endswith('Hand')):
                desired = base.to_quaternion()
                if target:
                    x, y, z, w = target
                    delta = BASIS @ Quaternion((w, x, y, z)).normalized() @ BASIS.inverted()
                    desired = delta @ bone.matrix_local.to_quaternion()
                    if role in axes and role in current['directions']:
                        direction = BASIS @ Vector(current['directions'][role])
                        if direction.length_squared > 1e-8:
                            desired = (delta @ axes[role]).rotation_difference(direction.normalized()) @ desired
                side = 0 if role.startswith('left') else 1
                if native_hands is not None and role.endswith('Hand'):
                    label = 'left' if side == 0 else 'right'
                    rest_palm = rest_palms[label]
                    if rest_palm is not None:
                        anchor = native.get(label)
                        rest_rotation = bone.matrix_local.to_quaternion()
                        identity = Quaternion()
                        goal = identity
                        if anchor and anchor['wrist_weight']:
                            source = Matrix(anchor['basis']).to_quaternion()
                            target_wrist = source @ rest_palm.inverted() @ rest_rotation
                            delta_wrist = desired.inverted() @ target_wrist
                            if delta_wrist.w < 0:
                                delta_wrist.negate()
                            amount = min(1., .68/max(.001,delta_wrist.angle)) * anchor['wrist_weight']
                            goal = identity.slerp(delta_wrist, amount)
                        last = wrist_offsets.get(label, goal)
                        distance = last.rotation_difference(goal).angle
                        step = min(1., .39 * 30 / bpy.context.scene.render.fps / max(.001, distance))
                        correction = last.slerp(goal,step)
                        wrist_offsets[label] = correction
                        desired = desired @ correction
                        displayed_palms[label] = desired @ rest_rotation.inverted() @ rest_palm
                flat_weight = contact.get('flat_weight', contact['flat'])[side]
                if role.endswith('Foot') and flat_weight:
                    orientation = desired @ bone.matrix_local.to_quaternion().inverted()
                    up = Vector((0, 0, 1))
                    turn = (orientation @ up).rotation_difference(up)
                    desired = Quaternion(turn.axis, min(turn.angle, math.radians(22))*flat_weight) @ desired
                if not (role.endswith('Toes') and contact['flat'][side]):
                    value = (base.to_quaternion().inverted() @ desired).normalized()
                    if role.endswith('Foot') and 'foot_follow' in contact:
                        value = Quaternion().slerp(value, contact['foot_follow'][side])
            elif finger:
                side, point, prefix, suffix, joint = finger
                direction = hand_directions.get(side, {}).get(point)
                amount = 1.
                if native_hands is not None and side in displayed_palms:
                    estimate = native.get(side, {}).get('directions', {}).get(str(point))
                    if estimate:
                        ray, amount = estimate
                        direction = displayed_palms[side] @ Vector(ray)
                if direction is not None:
                    next_num = ('０１２' if prefix == DIGITS[0] else '１２３')[min(2, joint + 1)]
                    endpoint = rig.data.bones.get(prefix + next_num + suffix) if joint < 2 else None
                    axis = (endpoint.head_local - bone.head_local if endpoint else bone.tail_local - bone.head_local)
                    reference = base.to_quaternion() @ bone.matrix_local.to_quaternion().inverted() @ axis
                    swing = reference.rotation_difference(direction)
                    limit = 1.25 if joint == 0 else 1.65
                    angle = min(limit, swing.angle) * amount
                    rotation = Quaternion(swing.axis, angle)
                    axes_inverse = base.to_quaternion().inverted()
                    value = (axes_inverse @ rotation @ base.to_quaternion()).normalized()
            if name in previous and value.dot(previous[name]) < 0:
                value.negate()
            previous[name] = value.copy()
            pb = rig.pose.bones[name]
            pb.rotation_quaternion = value
            pb.keyframe_insert('rotation_quaternion', frame=frame, group=name)
            if index == 0:
                pb.keyframe_insert('rotation_quaternion', frame=1, group=name)
            posed[name] = base @ value.to_matrix().to_4x4()
        x = (current['center'][0] - center) * scale
        rig.location = neutral_location + Vector((x, 0, 0))
        bpy.context.view_layer.update()
        sole = mesh_min_z(shoe)
        lift = min(.16 * height, float(contact['lift_pixels']) * scale)
        rig.location.z += lift - sole
        rig.keyframe_insert('location', frame=frame, group='Floor')
        if index == 0:
            rig.keyframe_insert('location', frame=1, group='Floor')
        for name in (*wired, *fingers):
            point = rig.matrix_world @ posed[name].translation
            point.z += lift - sole
            bounds[0], bounds[1] = min(bounds[0], point.x), max(bounds[1], point.x)
            bounds[2], bounds[3] = min(bounds[2], point.z), max(bounds[3], point.z)
    for layer in rig.animation_data.action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for curve in bag.fcurves:
                    for point in curve.keyframe_points:
                        point.interpolation = 'LINEAR'
    return bounds


def main():
    role, target, *arguments = sys.argv[sys.argv.index('--') + 1:]
    target = Path(target).resolve()
    if not arguments and (target.suffix.lower() != '.png' or target.exists()):
        raise ValueError("Choose a new .png path for a still")
    scene = bpy.context.scene
    scene.frame_set(1)
    rig, skirt, collider, body, shoe = [scene.objects[name] for name in PARTS[role]]
    height = (rig.matrix_world @ rig.data.bones['頭'].head_local).z - mesh_min_z(shoe) + .85
    scene.render.resolution_percentage = 100
    if not arguments:
        skirt.hide_set(False)
        skirt.hide_render = False
        setup_stage(scene, height, 0, height * 1.1)
        scene.render.resolution_x = scene.render.resolution_y = 640
        scene.render.image_settings.file_format = 'PNG'
        scene.eevee.taa_render_samples = 12
        scene.render.filepath = str(target)
        bpy.ops.render.render(write_still=True)
        return
    data = json.loads(Path(arguments[0]).read_bytes())
    evidence = Path(arguments[0]).resolve().with_name('performance.npz')
    if role == 'anon' and not evidence.is_file():
        raise FileNotFoundError(evidence)
    target.mkdir(parents=True, exist_ok=False)
    poses = data['poses']
    scene.render.fps = round(data['fps'])
    scene.render.fps_base = scene.render.fps / data['fps']
    scene.frame_start, scene.frame_end = 1, len(poses) + WARMUP
    if scene.rigidbody_world:
        clear_cache(scene.rigidbody_world.point_cache, scene.frame_end)
    cloth = dress_for_motion(scene, rig, skirt, collider, body, height, scene.frame_end)
    contact = data['support']
    scene['Dance ground'] = 'Bilateral sole clearance; fixed mesh collision plane'
    left, right, low, high = keyframes(rig, shoe, poses, contact, height, data.get('native_hands'))
    width, height_px = data.get('size', [1280, 720])
    bottom, top = min(0., low - height * .1), high + height * .19
    span = max((top - bottom) * 1.12 * width / height_px, (right - left) + height * .53)
    setup_stage(scene, height, (left + right) / 2, span, (top + bottom) / 2)
    scene.render.resolution_x, scene.render.resolution_y = width, height_px
    scene.render.image_settings.file_format = 'JPEG'
    scene.render.image_settings.quality = 94
    scene.eevee.taa_render_samples = 6
    scene.eevee.use_raytracing = False
    scene.render.use_persistent_data = True
    bpy.context.view_layer.objects.active = skirt
    scene.frame_set(1)
    print('BAKING', flush=True)
    with bpy.context.temp_override(point_cache=cloth.point_cache, object=skirt, active_object=skirt):
        result = bpy.ops.ptcache.bake(bake=True)
    if 'FINISHED' not in result or not cloth.point_cache.is_baked:
        raise RuntimeError('Blender did not complete the cloth bake')
    scene.frame_set(WARMUP + 1)
    scene.frame_start = WARMUP + 1
    if role == 'anon':
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from native_anon_bound_hair import bake_bound_hair
        bake_bound_hair(scene, rig, scene.objects['ano_hair'], target / 'anchored-hair.pc2')
        if evidence.is_file():
            import numpy as np
            from native_anon_performance_mesh import measure
            from native_anon_finger_performance import finger_animation, write_animation
            from native_anon_dance_stage import apply_stage, preserve_baked_skirt
            from native_anon_sole import planted_feet
            from native_anon_plant_anchor import pin_stationary_pair, seat_planar_contact
            from native_anon_double_support import settle_double_support
            from native_anon_sway_room import room_for_sway
            from native_anon_hand_clearance import prevent_hand_contact
            from native_anon_digit_clearance import finger_depth_clearance
            from native_anon_final_sleeves import fit_final_sleeves
            from native_anon_studio_floor import finish_floor
            with np.load(evidence) as bundle:
                observed = dict(bundle)
            measured = measure(scene, rig, body, shoe)
            rotations, _ = finger_animation(measured, observed, scene.render.fps / scene.render.fps_base)
            write_animation(scene, rig, rotations)
            preserve_baked_skirt(scene, skirt, target / 'skirt-local.pc2')
            stage = apply_stage(scene, rig, measured, observed)
            paired_weights = None
            profile = None
            if 'foot_evidence' in data:
                from verify_dance_foot_contact import paired_support, stabilize_support_switches
                paired_weights = paired_support(observed, data['foot_evidence'], data['fps'])
                if 'shoe_axes' in observed:
                    from privacy_skeleton.native_dance_ground import side_on_contact
                    profile = side_on_contact(observed['shoe_axes'], observed['camera'], paired_weights,
                                              observed['size'], data['fps'])
            sole_data = planted_feet(scene, rig, shoe, observed, contact, stage['stance'], profile)
            seat_planar_contact(scene, rig, shoe, stage['stance'], observed['cuts'])
            settle_double_support(scene, rig, shoe, observed, sole_data, paired_weights)
            if 'foot_evidence' in data:
                stabilize_support_switches(scene, rig, data['foot_evidence'])
                pin_stationary_pair(scene, rig, shoe, observed, paired_weights)
            room_for_sway(scene, rig, scene.objects['ano_hair'], target / 'hair-room.pc2')
            prevent_hand_contact(scene, rig)
            finger_depth_clearance(scene, rig)
            if data.get('foot_evidence', {}).get('arms'):
                from native_anon_elbow_continuity import elbow_continuity
                elbow_continuity(scene, rig, data['foot_evidence'])
            fit_final_sleeves(scene, rig, scene.objects['ano_hair'], target / 'hair-clearance.pc2')
            finish_floor(scene, rig, shoe)
    if 'foot_evidence' in data:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from verify_dance_foot_contact import verify_rendered_feet
        flagged = verify_rendered_feet(scene, rig, data['foot_evidence'])
        (target/'foot-contact-review.json').write_text(json.dumps({
            'frames': len(poses), 'continuity':data.get('foot_continuity', {}),
            'unsupported_reversals':flagged}, ensure_ascii=False), encoding='utf-8')
        if flagged:
            times = ', '.join(f"{e['seconds']:.2f}" for e in flagged[:8])
            raise RuntimeError(f'Foot contact changed discontinuously at {times}s')
    if 'face' in data:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from native_dance_face_keys import apply_face
        apply_face(scene, role, data['face'], WARMUP + 1, len(poses))
    scene.render.filepath = str(target / 'f')
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(target / 'editable.blend'), compress=True)
    print('RENDERING', flush=True)
    bpy.ops.render.render(animation=True)
    print('DANCE_COMPLETE', len(poses), flush=True)


if __name__ == '__main__':
    main()
