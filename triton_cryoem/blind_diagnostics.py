"""Reference-free map diagnostics and fail-closed stage gates.

Morphology cannot identify a correct fold. Passing these checks is necessary,
not a convergence certificate; only independent-data validation supports detail.
"""
from __future__ import annotations
import numpy as np


def morphology(volume, support_radius):
    v=np.asarray(volume,dtype=np.float64)
    if v.ndim!=3 or len(set(v.shape))!=1 or not np.isfinite(v).all():
        raise ValueError('volume must be finite and cubic')
    d=len(v);z,y,x=np.meshgrid(*(np.arange(d)-d//2 for _ in range(3)),indexing='ij')
    r=np.sqrt(x*x+y*y+z*z);ball=r<=support_radius
    w=np.maximum(v*v-.1*(v*v).max(),0)*ball
    if w.sum()<=0:return dict(valid=False,inertia_axis_ratio=None,reason='no measurable density')
    points=np.stack((z[ball],y[ball],x[ball]),1);wb=w[ball]
    center=(points*wb[:,None]).sum(0)/wb.sum()
    pc=points-center;cov=(pc.T*wb)@pc/wb.sum();eig=np.linalg.eigvalsh(cov)
    mass=np.maximum(v,0)*ball;total=mass.sum()
    shell=np.rint(r).astype(int)
    radial=np.bincount(shell.ravel(),weights=v.ravel())/np.maximum(np.bincount(shell.ravel()),1)
    centered=v[ball]-v[ball].mean();nr=v[ball]-radial[shell[ball]]
    from scipy.ndimage import label
    mask=ball&(v>.2*v.max());components,count=label(mask)
    compmass=np.bincount(components.ravel(),weights=mass.ravel())[1:]
    return dict(valid=True,centroid_zyx_px=center.tolist(),inertia_eigenvalues_px2=eig.tolist(),
        inertia_axis_ratio=float(eig[-1]/max(eig[0],1e-30)),
        core_mass_fraction=float(mass[r<=support_radius*.5].sum()/max(total,1e-30)),
        peripheral_mass_fraction=float(mass[r>=support_radius*.8].sum()/max(total,1e-30)),
        participation_voxels=float(total**2/max((mass*mass).sum(),1e-30)),
        largest_component_fraction=float(compmass.max()/max(compmass.sum(),1e-30)) if count else 0.,
        components_at_20pct_peak=count,
        nonradial_energy_fraction=float((nr*nr).sum()/max((centered*centered).sum(),1e-30)),
        interpretation='Morphology is a necessary diagnostic, not proof of a correct fold.')


def shell_fsc(a,b):
    a,b=np.asarray(a),np.asarray(b)
    if a.shape!=b.shape or a.ndim!=3 or len(set(a.shape))!=1:raise ValueError('matching cubic maps required')
    d=len(a);fa=np.fft.rfftn(a);fb=np.fft.rfftn(b)
    k=np.fft.fftfreq(d)*d
    z,y,x=np.meshgrid(k,k,np.arange(d//2+1),indexing='ij');shell=np.rint(np.sqrt(x*x+y*y+z*z)).astype(int)
    mult=np.full_like(x,2.,dtype=float);mult[:,:,0]=1
    if d%2==0:mult[:,:,-1]=1
    valid=shell<=d//2
    def bins(v):return np.bincount(shell[valid],weights=(v*mult)[valid],minlength=d//2+1)
    return bins((fa*fb.conj()).real)/np.sqrt(np.maximum(bins(abs(fa)**2)*bins(abs(fb)**2),1e-60))


def first_fsc_crossing(curve,threshold,pixel,*,start_shell=2):
    f=np.asarray(curve);d=2*(len(f)-1)
    if not np.isfinite(f).all() or f[start_shell]<threshold:return None
    for j in range(start_shell+1,len(f)):
        if f[j]<threshold:
            r=j-1+(f[j-1]-threshold)/(f[j-1]-f[j])
            return float(d*pixel/r)
    return None  # Not a demonstrated crossing; report Nyquist censoring separately.


def convergence_gate(shape_metrics,*,unmasked=None,true_fsc=None,pixel=1.,independent_halves=False):
    reasons=[]
    if not shape_metrics.get('valid'):reasons.append('invalid density')
    ratio=shape_metrics.get('inertia_axis_ratio')
    if ratio is None or ratio>=2:reasons.append('inertia axis ratio >= 2')
    if shape_metrics.get('core_mass_fraction',0)<.1:reasons.append('empty core')
    if shape_metrics.get('largest_component_fraction',0)<.8:reasons.append('fragmented density')
    if shape_metrics.get('nonradial_energy_fraction',0)<.05:reasons.append('nearly radial density lacks resolved shape')
    out=dict(morphology_pass=not reasons,reasons=reasons,phase3_allowed=False)
    if unmasked is not None or true_fsc is not None:
        if not independent_halves:reasons.append('independent halves not established')
        if unmasked is None or true_fsc is None:reasons.append('missing required FSC curve')
        else:
            resolutions={}
            for name,curve in (('unmasked',unmasked),('FSC_true',true_fsc)):
                for t,limit in ((.5,4.),(.143,3.2)):
                    value=first_fsc_crossing(curve,t,pixel)
                    resolutions[f'{name}_{t}']=value
                    if value is None or value>=limit:reasons.append(f'{name} does not cross {t} below {limit} A')
            out['resolutions_A']=resolutions
        out['phase3_allowed']=not reasons
    return out
