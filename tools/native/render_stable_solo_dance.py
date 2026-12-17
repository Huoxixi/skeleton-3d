# SPDX-License-Identifier: GPL-3.0-only
"""Render a portrait from an animated orthographic stage and a measured full-body frame envelope."""
import argparse
from pathlib import Path
import sys
import bpy
import numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
sys.path.insert(0,str(Path(__file__).resolve().parent))
from native_dance_solo_camera import viewing_path


def portrait_camera(scene, original, pose, image_size, unit, path, first):
    basis=np.asarray(pose.to_quaternion().to_matrix())
    origin=np.asarray(pose.translation)
    camera_data=original.data.copy()
    camera_data.animation_data_clear()
    camera_data.sensor_fit='HORIZONTAL'
    camera_data.shift_x=camera_data.shift_y=0.
    camera=bpy.data.objects.new('Stable portrait camera',camera_data)
    scene.collection.objects.link(camera)
    camera.rotation_mode='QUATERNION'
    camera.rotation_quaternion=pose.to_quaternion()
    scene.camera=camera
    scene.render.resolution_x=1080;scene.render.resolution_y=1920;scene.render.resolution_percentage=100
    scene.render.use_border=False
    for i,(cx,cy,w) in enumerate(zip(*path)):
        camera.location=origin+basis[:,0]*(cx-image_size[0]/2)*unit-basis[:,1]*(cy-image_size[1]/2)*unit
        camera.data.ortho_scale=w*unit
        camera.keyframe_insert('location',frame=first+i)
        camera.data.keyframe_insert('ortho_scale',frame=first+i)
    return camera


def render(bounds_file, previous_crop, output):
    scene=bpy.context.scene
    original=scene.camera
    first,last=scene.frame_start,scene.frame_end
    scene.frame_set(first)
    if original.data.type!='ORTHO':
        raise ValueError('This stage renderer expects an orthographic camera')
    bounds=np.load(bounds_file)
    if len(bounds)!=last-first+1:
        raise ValueError('One body envelope per animation frame is required')
    pose=original.matrix_world.copy()
    basis=np.asarray(pose.to_quaternion().to_matrix())
    origin=np.array(pose.translation)
    image_size=np.array([scene.render.resolution_x,scene.render.resolution_y])
    frame=np.array(original.data.view_frame(scene=scene))
    unit=np.ptp(frame[:,0])/image_size[0]
    nominal=(bounds[:,:2].min(0)+bounds[:,2:].max(0))*.5
    # Static stage points distributed across the center, sides, wall and floor.
    anchors=[Vector(origin + basis[:,0]*u*unit + basis[:,1]*v*unit - 16*basis[:,2])
             for u,v in ((0,0),(-120,160),(120,160),(-140,-200),(140,-200),(20,-255))]
    ref_bounds=[];reference_x=[];zoom=[];old_projection=[]
    crop=np.load(previous_crop) if previous_crop else None
    for i,(left,top,right,bottom) in enumerate(bounds):
        scene.frame_set(first+i)
        frame=np.array(original.data.view_frame(scene=scene))
        lower,upper=frame[:,:2].min(0),frame[:,:2].max(0)
        points=np.array([[left,top],[right,top],[right,bottom],[left,bottom],nominal])
        local_xy=points/image_size*(upper-lower)*[1,-1]+[lower[0],upper[1]]
        posed=original.matrix_world
        world=local_xy@np.asarray(posed.to_quaternion().to_matrix())[:,:2].T+np.asarray(posed.translation)
        ref=(world-origin)@basis[:,:2]/unit*[1,-1]+image_size*.5
        ref_bounds.append([*ref[:4].min(0),*ref[:4].max(0)])
        reference_x.append(ref[-1,0])
        zoom.append(-np.log((upper[0]-lower[0])/(unit*image_size[0])))
        if crop is not None:
            row=[]
            for point in anchors:
                q=world_to_camera_view(scene,original,point)
                pixel=(np.array([q.x,1-q.y])*image_size-[crop['x'][i],crop['y']])*1080/crop['w']+[540,960]
                row.append(pixel)
            old_projection.append(row)
    fps=scene.render.fps/scene.render.fps_base
    x,y,width=viewing_path(np.asarray(ref_bounds),np.asarray(reference_x),np.asarray(zoom),fps)
    camera=portrait_camera(scene,original,pose,image_size,unit,(x,y,width),first)
    projection=[]
    for f in range(first,last+1):
        scene.frame_set(f)
        xy=[world_to_camera_view(scene,camera,point) for point in anchors]
        projection.append([[v.x*1080,(1-v.y)*1920] for v in xy])
    output.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(output/'camera.npz',x=x,y=y,width=width,bounds=ref_bounds,
                        measured_source_x=reference_x,source_zoom=zoom,before=old_projection,after=projection)
    scene.frame_set(first)
    scene.render.image_settings.file_format='JPEG'
    scene.render.image_settings.quality=97
    scene.eevee.taa_render_samples=4
    scene.render.use_persistent_data=True
    folder=output/'render';folder.mkdir(exist_ok=True)
    scene.render.filepath=str(folder/'f')
    print('STABLE_PORTRAIT',first,last,flush=True)
    bpy.ops.render.render(animation=True)
    if not all((folder/f'f{f:04d}.jpg').is_file() for f in range(first,last+1)):
        raise RuntimeError('Missing portrait frame')
    print('COMPLETE',last-first+1,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--bounds',type=Path,required=True)
    parser.add_argument('--previous-crop',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    opts=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    render(opts.bounds,opts.previous_crop,opts.output.resolve())
