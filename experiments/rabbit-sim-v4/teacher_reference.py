"""CPU SO-101 pick/place expert specific to the project's Isaac USD.

Input: observed object/goal coordinates in the base-aligned table frame, metres.
Output: absolute simulated joint targets in USD order, radians. The expert never reads
object state, images, the robot bus or Isaac. The caller chooses its pose estimator.
"""
from __future__ import annotations

from math import atan2, pi, hypot, ceil
import numpy as np

# Reduced planar chain of ../smolvla-so101/sim/so101_pick_place.usda.
# The pinned USD has mounting-axis roundoff < 1e-5 rad. Cross-check each chosen
# pose with SO101Kinematics, retaining the USD as the source of truth.
SX, SY, SZ = .0230745, .0207909, .8390003
UPPER, FORE = hypot(.028, .11257), hypot(.1349, .0052)
A, B = atan2(.11257, .028), atan2(.0052, .1349)
PAN_OFFSET, LATERAL = .0303992, -.0001778
WRIST = .0611
FIXED_X, FIXED_Z, TIP_Y = -.0126363, -.08869, -.0012
LIMITS = np.radians([[-109.9998,109.9998],[-100.,100.],[-100.,90.],[-94.9998,94.9998],
                     [-160.,160.],[-10.,100.]])


def _jaw(g):
    return .0202-.021*np.cos(g)+.070*np.sin(g), -.0234-.021*np.sin(g)-.070*np.cos(g)


def _wrap(theta):
    return (theta+pi) % (2*pi)-pi


def _inverse(x,y,z,theta,pitch,grip=.5):
    """Two-link cosine rule with a chosen wrist pitch and projected grasp direction.

    Handles broadcast arrays. Positive pitch is downward. keep the proximal
    (positive elbow bend) solution; the other is outside this servo's limits.
    """
    x,y,z,theta,pitch,grip=np.broadcast_arrays(x,y,z,theta,pitch,grip)
    dx,dy=x-SX,y-SY
    radius=np.hypot(dx,dy)
    bearing=np.arctan2(dy,dx)
    sin_p,cos_p=np.sin(pitch),np.cos(pitch)
    jx,jz=_jaw(grip)
    tip_x=(FIXED_X+jx)/2
    reach=WRIST-(FIXED_Z+jz)/2
    skew=(jz-FIXED_Z)/(jx-FIXED_X)
    pan=-bearing
    for _ in range(5):
        # Roll and pan are weakly coupled by the gripper's lateral offset.
        rel=theta+pan
        c,s=np.cos(rel),np.sin(rel)
        norm=np.hypot(c,s*sin_p)
        value=-s*cos_p*skew/np.maximum(norm,1e-8)
        roll=_wrap(np.arctan2(s*sin_p,c)+np.arcsin(np.clip(value,-1.,1.)))
        side=LATERAL+tip_x*np.sin(roll)+TIP_Y*np.cos(roll)
        pan=np.arcsin(np.clip(side/np.maximum(radius,1e-8),-1.,1.))-bearing
    offset=tip_x*np.cos(roll)-TIP_Y*np.sin(roll)
    forward=radius*np.cos(bearing+pan)-PAN_OFFSET-reach*cos_p-offset*sin_p
    height=z-SZ+reach*sin_p-offset*cos_p
    cosine=(forward*forward+height*height-UPPER**2-FORE**2)/(2*UPPER*FORE)
    bend=np.arccos(np.clip(cosine,-1.,1.))
    elbow=bend-A+B
    lift=A-np.arctan2(height,forward)-np.arctan2(FORE*np.sin(bend),UPPER+FORE*np.cos(bend))
    flex=pitch-lift-elbow
    q=np.stack((pan,lift,elbow,flex,roll,grip),axis=-1)
    valid=((np.abs(side)<radius) & (np.abs(cosine)<=1.) & (np.abs(value)<=1.)
           & np.all((q>=LIMITS[:,0]) & (q<=LIMITS[:,1]),axis=-1))
    return q,valid



def _min_edge(q):
    """Conservative tip-height checks on the measured collision edge vertices."""
    pan,lift,elbow,flex,roll,g=np.moveaxis(q,-1,0)
    pitch=lift+elbow+flex
    c=np.cos(pitch)
    xx,yy,zz=c*np.cos(roll),-c*np.sin(roll),np.sin(pitch)
    wrist_z=SZ+UPPER*np.sin(A-lift)+FORE*np.sin(B-lift-elbow)
    base_z=wrist_z-WRIST*zz
    fixed=base_z-.010*xx+.0015*yy-.10443*zz
    jaw_x=.0202-.010*np.cos(g)+.082*np.sin(g)
    jaw_z=-.0234-.010*np.sin(g)-.082*np.cos(g)
    jaw=base_z+jaw_x*xx+.0013*yy+jaw_z*zz
    return np.minimum(fixed,jaw)


def _xy(p,name):
    p=np.asarray(p,dtype=float)
    if p.shape!=(2,) or not np.all(np.isfinite(p)):
        raise ValueError(f'{name}: expected two finite values')
    return p


def _candidates(xy,angles,table,*,height,hover,grip,opened,closed,acquire):
    # Find a near-vertical pose for both contact and hover. A constrained
    # wrist can reach more points if a lower hover remains available.
    x,y=xy.T[:, :,None,None]
    angles=angles[:,None,None]
    pitch=np.radians(np.arange(30.,123.,2.))[None,:,None]
    low=table+height
    high=table+np.unique([hover,min(hover,.068),min(hover,.055)])[None,None,:]
    qlow,valid_low=_inverse(x,y,low,angles,pitch,grip)
    qhigh,valid_high=_inverse(x,y,high,angles,pitch,grip)
    # Check the tips with open and closed gripper, including the lowest
    # intermediate jaw point. One extreme can dip below the table on a tilt.
    cheapest=np.full(qlow.shape[:-1],np.inf)
    for g in (opened,closed,.21,.54):
        qlow[...,5]=g
        cheapest=np.minimum(cheapest,_min_edge(qlow)-table)
    qlow[...,5]=grip
    valid_low &= cheapest>=.002
    valid_high &= _min_edge(qhigh)-table>=.030
    # Prefer a neutral wrist roll on contact, and avoid the elbow singularity.
    low_cost=np.where(valid_low,
        2.0*np.abs(pitch-pi/2)+.04*np.abs(qlow[...,4])+
        2.0*np.maximum(.12-(qlow[...,2]+A-B),0)+
        24*np.maximum(.006-cheapest,0), np.inf)
    low_idx=low_cost[...,0].argmin(1)
    idx=np.arange(len(x))
    low_pose=qlow[idx,low_idx,0]
    low_cost=low_cost[idx,low_idx,0]
    high_cost=np.where(valid_high,
        np.abs(pitch-pi/2)+np.abs(pitch-np.sum(low_pose[:,1:4],axis=1)[:,None,None])+
        6*(table+hover-high)+.20*np.abs(qhigh[...,4]-low_pose[:,4,None,None]), np.inf)
    high_idx=np.unravel_index(high_cost.reshape(len(x),-1).argmin(1),qhigh.shape[1:3])
    high_pose=qhigh[idx,*high_idx]
    high_cost=high_cost[idx,*high_idx]
    cost=low_cost+high_cost
    if not np.isfinite(cost).any():
        raise ValueError(('pickup' if acquire else 'placement')+': no above-table IK solution')
    return low_pose,high_pose,cost,high[0,0,high_idx[1]]


def _clearance(start,targets):
    knots=np.vstack((start,targets))
    # The commanded path is a monotone smoothstep in joint space.
    checks=knots[:-1,None,:]+np.linspace(0.,1.,25)[None,:,None]*np.diff(knots,axis=0)[:,None,:]
    return _min_edge(checks).min(1)


def _plan(model,workcell,source_xy,grip_axis_xy,goal_xy,*,start=None,
                hover=.080,grasp=.022,lower=.023,grip=.50,opened=1.15,closed=.0,
                pick_offset=0.,drop_offset=-.010,goal_axis_xy=None,speed=1.0):
    """Plan an eight-phase trajectory from estimates, without querying an environment.

    model: SO101Kinematics for authoritative FK checks. Pass None for CPU-only
    dataset generation using the pinned analytic SO-101 chain.
    grip_axis_xy: unoriented transverse direction of the toy. goal_axis_xy is
    optional; by default choose a diagonal to maximize final footprint margin.
    pick/drop offsets are metres along the selected fixed-to-moving finger axis.
    """
    source=_xy(source_xy,'source')
    goal=_xy(goal_xy,'goal')
    axis=_xy(grip_axis_xy,'axis')
    if np.linalg.norm(axis)<1e-7:
        raise ValueError('empty grip axis')
    table=float(workcell['table_surface_z_m'])
    if (not np.isfinite([table,hover,grasp,lower,grip,opened,closed,pick_offset,drop_offset,speed]).all()
            or not (.014<=grasp<=.045 and .014<=lower<=.055 and max(grasp,lower)+.024<=hover<=.15
                    and .25<=grip<=.75 and .8<opened<=1.30 and -.15<=closed<=.30
                    and abs(drop_offset)<=.04 and abs(pick_offset)<=.04 and .25<=speed<=2.5)):
        raise ValueError('invalid motion settings')
    begin=np.asarray(np.zeros(6) if start is None else start,dtype=float)
    if begin.shape!=(6,) or not np.isfinite(begin).all() or not (
            (begin>=LIMITS[:,0]-.001)&(begin<=LIMITS[:,1]+.001)).all():
        raise ValueError('invalid measured start')
    center=np.array(workcell.get('table_center_xy_m',[.2,0]))
    size=np.array(workcell.get('table_size_xyz_m',[.8,.7,.72]))[:2]
    goal_half=np.array(workcell.get('goal_size_xy_m',[.08,.08]))/2
    if (np.any(abs(goal-center)+goal_half>size/2+1e-7) or np.any(abs(source-center)>size/2)):
        raise ValueError('pose outside table')
    theta=atan2(axis[1],axis[0])
    pick_angles=np.array([theta,theta+pi])
    if goal_axis_xy is None:
        dest_angles=np.radians([45.,135.,-135.,-45.])
    else:
        g=_xy(goal_axis_xy,'goal axis')
        if np.linalg.norm(g)<1e-7:
            raise ValueError('empty goal axis')
        dest_angles=atan2(g[1],g[0])+np.array([0.,pi])
    def anchors(xy,angles,delta):
        return xy+delta*np.stack((np.cos(angles),np.sin(angles)),axis=1)
    picks=anchors(source,pick_angles,pick_offset)
    places=anchors(goal,dest_angles,drop_offset)
    opts=dict(hover=hover,grip=grip,opened=opened,closed=closed)
    p_low,p_high,p_score,p_z=_candidates(picks,pick_angles,table,height=grasp,acquire=True,**opts)
    g_low,g_high,g_score,g_z=_candidates(places,dest_angles,table,height=lower,acquire=False,**opts)
    # Avoid spinning the wrist across the roll discontinuity during transfer.
    turns=abs(p_high[:,4,None]-g_high[:,4])
    cost=p_score[:,None]+g_score+.18*turns+.05*abs(p_high[:,4,None]-begin[4])
    for index in cost.ravel().argsort():
        i,j=divmod(index,len(dest_angles))
        if not np.isfinite(cost[i,j]):
            break
        targets=np.stack((p_high[i],p_low[i],p_low[i],p_high[i],g_high[j],g_low[j],g_low[j],g_high[j]))
        targets[:,5]=[opened,opened,closed,closed,closed,closed,opened,opened]
        free=_clearance(begin,targets)-table
        if np.min(free)>=.0005 and min(free[0],free[4])>=.027:
            break
    else:
        raise ValueError('trajectory: insufficient table clearance')
    if not np.isfinite(cost[i,j]):
        raise ValueError('trajectory: insufficient table clearance')
    labels=('approach','descend','close','lift','transfer','lower','release','retreat')
    durations=(2.6,1.6,1.4,1.6,2.4,1.6,1.4,1.6)
    holds=(.3,.4,.5,.4,.4,.4,.4,.3)
    points=np.vstack((np.tile(picks[i],(4,1)),np.tile(places[j],(4,1))))
    heights=(p_z[i],table+grasp,table+grasp,p_z[i],g_z[j],table+lower,table+lower,g_z[j])
    hz=float(workcell['control_hz'])
    previous=begin
    records=[]
    for n,q in enumerate(targets):
        tcp=np.r_[points[n],heights[n]]
        error=None
        if model is not None:
            if not np.all((q>=model.limits[:,0]) & (q<=model.limits[:,1])):
                raise ValueError('USD joint limits exceeded')
            error=float(np.linalg.norm(model.tcp(np.r_[q[:5],grip])-tcp))
            if not np.isfinite(error) or error>.00010:
                raise ValueError(f'USD model or pose does not match SO-101 analytic IK ({error:.5f} m)')
        # As in Episode.move(), smoothstep peak speed is 1.5 times the average.
        ticks=max(ceil(durations[n]*hz/speed),ceil(np.max(np.abs(q-previous))/.06))
        records.append(dict(phase=labels[n],command_rad=q.tolist(),duration_s=float(ticks/hz),
                            hold_s=holds[n],target_m=tcp.tolist(),ik_residual_m=error,
                            planning_grip_rad=grip,nominal_clearance_m=float(free[n]),
                            axis_rad=float(_wrap(pick_angles[i] if n<4 else dest_angles[j]))))
        previous=q
    return records


def trajectory(steps,hz,start=None):
    """Discrete command sequence for independently reset simulated episodes."""
    q=np.asarray(np.zeros(6) if start is None else start,dtype=float)
    if not np.isfinite(hz) or hz<=0 or q.shape!=(6,) or not np.isfinite(q).all():
        raise ValueError('invalid rate or start')
    commands=[]
    names=[]
    for entry in steps:
        target=np.asarray(entry['command_rad'],float)
        if target.shape!=(6,) or not np.isfinite(target).all() or not np.all(
                (target>=LIMITS[:,0]) & (target<=LIMITS[:,1])):
            raise ValueError('invalid trajectory target')
        n=max(round(entry['duration_s']*hz),ceil(np.max(np.abs(target-q))/.06),1)
        hold=max(0,round(entry['hold_s']*hz))
        t=np.minimum(1,np.arange(1,n+hold+1)/n)[:,None]
        commands.append(q+(target-q)*(t*t*(3-2*t)))
        names.extend([entry['phase']]*(n+hold))
        q=target
    if not commands:
        raise ValueError('no motion phases')
    return np.vstack(commands),names


STOW = np.radians([105., 0., 0., 0., 0., 0.])


def plan_stow(workcell, start, *, speed=1.0):
    """Return from a released, elevated retreat pose to the top-camera reset view.

    Keep the jaw open and yaw fixed during the first part of the rise. The
    subsequent sweep can close the empty gripper high above the scene. This
    validates nominal Isaac fingertip clearance, not object contact or occupancy.
    """
    q=np.asarray(start,dtype=float)
    if q.shape!=(6,) or not np.isfinite(q).all() or not np.all(
            (q>=LIMITS[:,0]-.001)&(q<=LIMITS[:,1]+.001)):
        raise ValueError('stow: invalid measured start')
    if not .25<=speed<=2.5 or q[5]<.80:
        raise ValueError('stow: start from an open retreat pose')
    table=float(workcell['table_surface_z_m'])
    hz=float(workcell['control_hz'])
    if not np.isfinite([table,hz]).all() or hz<=0:
        raise ValueError('stow: invalid scene')
    hover=q.copy()
    hover[1:4]*=.58
    hover=np.clip(hover,*LIMITS.T)
    free=_clearance(q,np.stack((hover,STOW)))-table
    if free[0]<.027 or free[1]<.064:
        raise ValueError('stow: insufficient clearance above table')
    result=[]
    for name,dest,duration,hold,clear in (
            ('clear',hover,.9,.1,free[0]), ('stow',STOW,2.4,.4,free[1])):
        ticks=max(ceil(duration*hz/speed),ceil(np.max(np.abs(dest-q))/.06))
        result.append(dict(phase=name, command_rad=dest.tolist(), duration_s=float(ticks/hz),
                           hold_s=hold, nominal_clearance_m=float(clear)))
        q=dest
    return result


def gravity_offset(q):
    """Quasistatic deflection of the unloaded Isaac articulation at a pose.

    Moments are computed about the three sagittal axes from the pinned USD
    masses and centers of mass. Isaac's joint stiffness is 17.8 N m/rad.
    Gripper contact and servo transients are deliberately not inferred.
    """
    q=np.asarray(q,dtype=float)
    yaw,lift,elbow,flex,roll,g=np.moveaxis(q,-1,0)
    pitch=lift+elbow+flex
    c1,s1=np.cos(lift),np.sin(lift)
    c2,s2=np.cos(lift+elbow),np.sin(lift+elbow)
    cp,sp=np.cos(pitch),np.sin(pitch)
    cr,sr=np.cos(roll),np.sin(roll)
    jx=.0202-.00157495*np.cos(g)+.0300244*np.sin(g)
    jz=-.0234-.00157495*np.sin(g)-.0300244*np.cos(g)
    wx=.0386143*cp+.000103312*sp
    gx=(.000213627*cr-.000245138*sr)*sp+.025187*cp
    jxr=(jx*cr-.0004755*sr)*sp-jz*cp
    t3=.079*wx+.087*gx+.012*jxr+(.087+.012)*WRIST*cp
    t2=t3+.104*(.0980701*c2+.00324376*s2)+(.079+.087+.012)*(.1349*c2+.0052*s2)
    t1=t2+.103*(.00838224*c1+.0898471*s1)+(.104+.079+.087+.012)*(.028*c1+.11257*s1)
    t4=cp*(.087*(.000213627*sr+.000245138*cr)+.012*(jx*sr+.0004755*cr))
    t5=-.012*(cp*cr*(.00157495*np.sin(g)+.0300244*np.cos(g))+
              sp*(-.00157495*np.cos(g)+.0300244*np.sin(g)))
    return np.stack((np.zeros_like(yaw),t1,t2,t3,t4,t5),axis=-1)*(9.81/17.8)


def _widen_release(steps,model,table,grip,distance):
    """Move both fingers away from the object when opening the single moving jaw."""
    if distance==0:
        return
    lower=steps[5]
    theta=lower['axis_rad']
    direction=np.array([np.cos(theta),np.sin(theta)])
    for phase in steps[6:8]:
        point=np.array(phase['target_m'])
        current=np.array(phase['command_rad'])
        pitch=np.sum(current[1:4])
        for delta in (distance,.66*distance,.33*distance):
            desired=point.copy()
            desired[:2]-=delta*direction
            q,ok=_inverse(*desired,theta,pitch,grip)
            if not ok or np.max(abs(q[:5]-current[:5]))>.35:
                continue
            residual=None if model is None else float(np.linalg.norm(model.tcp(q)-desired))
            if residual is not None and (not np.isfinite(residual) or residual>.0001):
                continue
            q[5]=current[5]
            free=_clearance(np.array(lower['command_rad']),q[None])[0]-table
            if free<.001:
                continue
            phase.update(command_rad=q.tolist(),target_m=desired.tolist(),
                         ik_residual_m=residual,nominal_clearance_m=float(free))
            break
        lower=phase


def _feedforward(steps,start,table,scale):
    actual=np.array([row['command_rad'] for row in steps])
    offset=gravity_offset(actual)
    # Residual factors from free-arm settled poses in Isaac's pilot trials.
    # No adjustment to jaw commands or feedthrough of privileged measurements.
    offset*=np.array([0.,1.09,.99,1.,1.,0.])*scale
    requested=np.clip(actual-offset,*LIMITS.T)
    free=_clearance(start,requested)-table
    if np.min(free)<.0005 or min(free[0],free[4])<.027:
        raise ValueError('trajectory: gravity-compensated commands dip below table')
    for row,pose,cmd,gap in zip(steps,actual,requested,free):
        row.update(geometric_rad=pose.tolist(),command_rad=cmd.tolist(),
                   command_clearance_m=float(gap))


def plan_motion(model,workcell,source_xy,grip_axis_xy,goal_xy,*,start=None,
                hover=.080,grasp=None,lower=None,grip=.50,opened=1.15,closed=None,
                pick_offset=None,drop_offset=None,goal_axis_xy=None,speed=1.0,
                profile='baseline',gravity=None,open_shift=None):
    """Plan from observed poses, including optional simulated actuator compensation.

    baseline preserves the initial analytic reference. adaptive uses free-arm
    gravity feedforward, a gentler grasp and bilateral release. Nominal TCP
    labels refer to geometric_rad, before compensation for passive deflection.
    """
    if profile not in ('baseline','adaptive'):
        raise ValueError('unknown motion profile')
    adaptive=profile=='adaptive'
    def default(v,a,b):
        return (a if adaptive else b) if v is None else float(v)
    grasp=default(grasp,.019,.022)
    lower=default(lower,.020,.023)
    closed=default(closed,.210,.0)
    pick_offset=default(pick_offset,-.001,.0)
    drop_offset=default(drop_offset,.001,-.010)
    gravity=default(gravity,1.,0.)
    open_shift=default(open_shift,.010,0.)
    if not (0<=gravity<=1.3 and 0<=open_shift<=.020):
        raise ValueError('invalid compensation setting')
    table=float(workcell['table_surface_z_m'])
    begin=np.asarray(np.zeros(6) if start is None else start,dtype=float)
    options=dict(start=begin,hover=hover,grasp=grasp,lower=lower,grip=grip,
                 opened=opened,closed=closed,pick_offset=pick_offset,drop_offset=drop_offset,
                 goal_axis_xy=goal_axis_xy,speed=speed)
    for _ in range(9):
        try:
            steps=_plan(model,workcell,source_xy,grip_axis_xy,goal_xy,**options)
            break
        except ValueError as exc:
            kind=str(exc).split(':',1)[0]
            if not adaptive or kind not in ('pickup','placement'):
                raise
            key='grasp' if kind=='pickup' else 'lower'
            # A tilted wrist may require a higher approach near the far edge.
            if options[key]>=.031:
                raise
            options[key]+=.003
    else:
        raise ValueError('no above-table IK solution')
    _widen_release(steps,model,table,grip,open_shift)
    if gravity:
        _feedforward(steps,begin,table,gravity)
    return steps
