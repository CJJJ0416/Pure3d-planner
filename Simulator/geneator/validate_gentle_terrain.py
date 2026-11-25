"""Measure regenerated stair meshes and compare them with the original terrain."""
import argparse
import json
from pathlib import Path

import numpy as np

from generate_wfc_multifloor import tile_library
from wfc_capability_features import build_features


def grade(record):
    if record['kind']=='ramp':return float(np.tan(record['slope_rad']))
    return record['riser_m']/record.get('tread_depth_m',record.get('tread_depth_at_mid_radius_m'))


def profile_probes(cfg,r):
    """Local tread interiors, including both flights and three across-width probes."""
    width,length=r['unrotated_footprint_m'];landing=cfg.get('connection_landing_m',.45)
    base=cfg['floor_z_m'][r['from_floor']];rise=r['rise_m'];w=r['width_m']
    probes=[];sequences=[]
    if r['kind']=='spiral':
        radius=(r['inner_radius_m']+r['outer_radius_m'])/2
        n=r['steps'];angles=-np.pi/2+(np.arange(n)+.5)*2*np.pi*r['turns']/n
        for a in angles:
            i=len(probes)//3
            for side in (0.,-.35,.35):
                rad=radius+side*w;probes.append([rad*np.cos(a),rad*np.sin(a),base+(i+1)*rise/n])
        sequences=[np.arange(n)*3]
    else:
        folded=r['kind']=='switchback' or (r['kind']=='ramp' and r['ramp_layout']=='switchback')
        flights=2 if folded else 1;run=r['flight_run_m']
        turn_y=length/2-landing-w
        for flight in range(flights):
            x=(-1 if flight==0 else 1)*(w+.25)/2 if folded else 0.
            start=(turn_y-run if flight==0 else turn_y) if folded else -(length-2*landing)/2
            direction=-1 if flight else 1
            n=r.get('steps',40)//flights if r['kind']!='ramp' else 40
            along=(np.arange(n+1)+.5)*r['tread_depth_m'] if r['kind']!='ramp' else np.linspace(.02,run-.02,n+1)
            z=(np.arange(n+1)*rise/flights/n if r['kind']!='ramp' else along/run*rise/flights)+base+flight*rise/flights
            sequence=[]
            for a,h in zip(along,z):
                sequence.append(len(probes))
                for side in (0.,-.35,.35):probes.append([x+side*w,start+direction*a,h])
            sequences.append(np.array(sequence))
    # The last tread alone does not establish connection to the surrounding
    # floor. Probe the actual approach and exit bridges as well.
    if r['kind']=='spiral':
        angle=-np.pi/2+2*np.pi*r['turns']*(1-.5/r['steps'])
        ux,uy=np.cos(angle),np.sin(angle)
        end=min((width/2-landing/2)/abs(ux),(length/2-landing/2)/abs(uy))
        for rad in np.linspace((r['inner_radius_m']+r['outer_radius_m'])/2,end,25):
            probes.append([rad*ux,rad*uy,base+rise])
    else:
        lower_x=-(w+.25)/2 if folded else 0.
        upper_x=(w+.25)/2 if folded else 0.
        first=(turn_y-run) if folded else -(length-2*landing)/2
        for y in np.linspace(-length/2+.01,first-.01,20):probes.append([lower_x,y,base])
        last=(turn_y-run) if folded else first+run
        # Stay inside faces rather than exactly on duplicated OBJ seam edges.
        for y in np.linspace(last+(-.002 if folded else .002),(-length/2+.01) if folded else (length/2-.01),25):
            probes.append([upper_x,y,base+rise])
        if folded:
            for x in np.linspace(lower_x,upper_x,15):probes.append([x,turn_y+w/2,base+rise/2])
    probes=np.asarray(probes,dtype=float)
    theta=np.deg2rad(cfg.get('yaw_deg',0)+r['rotation_deg'])
    rot=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    probes[:,:2]=probes[:,:2]@rot.T+np.asarray(r['center_world_xyz'])[:2]
    return probes,sequences


def ray_measure(mesh,points):
    origins=points+[0.,0.,.025]
    locations,ids,_=mesh.ray.intersects_location(origins,np.tile([0.,0.,-1.],(len(points),1)),multiple_hits=False)
    measured=np.full(len(points),np.nan);measured[ids]=locations[:,2]
    return measured


def main():
    import trimesh
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--scene',type=Path,required=True)
    a=p.parse_args();old=json.loads(a.source.read_text());new=json.loads((a.scene/'scene.json').read_text());cfg=new['config']
    cap=cfg['geometry_variant']['max_riser_m'];factor=cfg['geometry_variant']['grade_factor'];width_factor=cfg['geometry_variant']['width_factor']
    full=trimesh.load(a.scene/'terrain.obj',force='mesh',process=False)
    originals={s['id']:s for s in old['stairs']};records=[];all_probes=[]
    for r in new['stairs']:
        before=originals[r['id']];mesh=trimesh.load(a.scene/(r['id']+'.obj'),force='mesh',process=False)
        points,seq=profile_probes(cfg,r);measured=ray_measure(mesh,points);err=np.abs(measured-points[:,2]);ratio=grade(r)/grade(before)
        assert np.isfinite(measured).all() and err.max()<2e-6,(r['id'],'tread probe failed',err.max())
        assert np.isclose(ratio,factor,atol=1e-9),(r['id'],'grade',ratio)
        assert np.isclose(r['width_m']/before['width_m'],width_factor)
        max_riser=None
        if r['kind']!='ramp':
            max_riser=max(max(float(np.diff(measured[s]).max(initial=0)),r['riser_m']) for s in seq)
            assert max_riser<=cap+2e-6,(r['id'],'riser',max_riser)
        all_probes.extend(points.tolist())
        records.append(dict(id=r['id'],kind=r['kind'],old_riser_m=before.get('riser_m'),riser_m=r.get('riser_m'),
            measured_max_riser_m=max_riser,old_width_m=before['width_m'],width_m=r['width_m'],
            old_grade=grade(before),grade=grade(r),grade_ratio=ratio,old_angle_deg=float(np.rad2deg(np.arctan(grade(before)))),
            angle_deg=float(np.rad2deg(np.arctan(grade(r)))),steps=r.get('steps'),old_steps=before.get('steps'),
            old_traversal_run_m=(before['rise_m']/grade(before)),traversal_run_m=r['rise_m']/grade(r),
            probes=len(points),maximum_tread_error_m=float(err.max())))
    # Check actual assembled geometry, not just its per-connection metadata.
    all_probes=np.asarray(all_probes);up_origins=all_probes+[0.,0.,.025]
    hits,ids,_=full.ray.intersects_location(up_origins,np.tile([0.,0.,1.],(len(all_probes),1)),multiple_hits=False)
    clearance=np.full(len(all_probes),np.inf);clearance[ids]=hits[:,2]-all_probes[ids,2]
    violations=np.flatnonzero(clearance<.5-1e-6)
    assert not len(violations),('Assembled stair overhead clearance <0.5 m',len(violations),clearance[violations].min())
    # Native WFC stair tiles have quantized height arrays. Measure every stair
    # template after tessellation so its independent risers also respect the cap.
    tiles=tile_library(cfg);tile_reports=[]
    for name,tile in tiles.items():
        if not name.startswith('steps_'):continue
        mesh=tile.get_mesh();flat=mesh.face_normals[:,2]>.999999
        levels=np.unique(np.round(mesh.triangles_center[flat,2],7));jump=float(np.diff(levels).max(initial=0))
        assert jump<=cap+2e-6,(name,'native floor stair height jump',jump)
        tile_reports.append(dict(name=name,maximum_level_gap_m=jump))
    feature_reports=[]
    for spec in cfg['capability_features']:
        if spec['kind']!='step':continue
        single=dict(cfg,capability_features=[spec]);parts,rec=build_features(single);r=rec[0]
        mesh=parts[r['floor']][0];levels=np.unique(np.round(mesh.triangles_center[mesh.face_normals[:,2]>.999999,2],7));jump=float(np.diff(levels).max(initial=0))
        assert jump<=cap+2e-6,(r['id'],'capability stair height',jump)
        original=next(x for x in old['capability_features'] if x['id']==r['id'])
        ratio=(r['riser_m']/r['actual_tread_depth_m'])/(original['riser_m']/original['actual_tread_depth_m'])
        assert np.isclose(ratio,factor)
        feature_reports.append(dict(id=r['id'],riser_m=r['riser_m'],measured_level_gap_m=jump,grade_ratio=ratio))
    landings=json.loads((a.scene/'landings.report.json').read_text())['ports']
    assert all(r['hits']==r['probes'] and max(r['height_error_m'])<2e-6 for r in landings)
    np.testing.assert_array_equal(old['config']['floor_z_m'],cfg['floor_z_m'])
    report=dict(passed=True,source=str(a.source.resolve()),scene=str(a.scene.resolve()),
        slope_definition='rise/tread for stairs and rise/run for ramps; spiral at walking mid-radius',
        variant=cfg['geometry_variant'],floor_z_m=cfg['floor_z_m'],connections=records,
        total_stair_probes=len(all_probes),clearance_checks=len(all_probes),clearance_violations=len(violations),
        minimum_finite_clearance_m=float(clearance[np.isfinite(clearance)].min()),
        native_stair_templates=tile_reports,capability_stairs=feature_reports,landing_ports=len(landings),
        validation_scope='Generated meshes, actual tread heights, overhead clearance and landing support. No robot traversal test.')
    (a.scene/'gentle_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    render(a.scene,old,new,records)
    print(json.dumps({k:v for k,v in report.items() if k not in ('connections','native_stair_templates','capability_stairs','variant')},indent=2))


def render(folder,old,new,records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,5,figsize=(19,8),layout='constrained')
    old_by_id={r['id']:r for r in old['stairs']};new_by_id={r['id']:r for r in new['stairs']}
    for ax,metric in zip(axes.flat,records):
        for r,color,label in [(old_by_id[metric['id']],'#777777','Original'),(new_by_id[metric['id']],'#0072b2','Gentle')]:
            run=r['rise_m']/grade(r)
            if r['kind']=='ramp':ax.plot([0,run],[0,r['rise_m']],c=color,label=label)
            else:
                depth=r.get('tread_depth_m',r.get('tread_depth_at_mid_radius_m'));n=r['steps']
                ax.step(np.arange(n+1)*depth,np.arange(n+1)*r['riser_m'],where='post',c=color,label=label)
        ax.set(title=metric['id'],xlabel='Cumulative tread / ramp run (m)',ylabel='Relative Z (m)')
        details=f"width: {metric['old_width_m']:.2f} → {metric['width_m']:.2f} m\ngrade ratio: {metric['grade_ratio']:.3f}"
        if metric['riser_m'] is not None:details+=f"\nriser: {metric['old_riser_m']*100:.1f} → {metric['riser_m']*100:.2f} cm"
        ax.text(.03,.97,details,transform=ax.transAxes,va='top',fontsize=8);ax.grid(alpha=.2);ax.legend(fontsize=8,loc='lower right')
    fig.suptitle('Large terrain: all 10 connections | half grade, 1.5× width, risers ≤10 cm\nFloor heights preserved. XY module spacing doubled to reserve longer wells.',fontsize=14)
    fig.savefig(folder/'stairs_comparison.png',dpi=145);plt.close(fig)


if __name__=='__main__':main()
