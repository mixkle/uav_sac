"""Frozen checkpoints, per-scene late metrics, paired bootstrap and rebuild."""
import csv,gzip,json
from pathlib import Path
import numpy as np
from ..runtime import atomic_json

GROUPS={
 'A_actor_type':['G0','A1','A3','A4','A5'],
 'B_motion_scaling':['G0','B2','B3','B4','B5'],
 'C_ue_encoding':['G0','C2','C3','C4'],
 'D_service_association':['G0','D2','D3','D4'],
 'E_global_observation':['G0','E2','E3'],
 'F_interactions':['G0','B4','A3','F1a','D4','F2a']}


def episode_metrics(data,names,seeds,env=None):
 a=dict(zip(names,data.transpose(2,0,1)));c=a['coverage'];h=c.shape[1]
 rows=[]
 for i,scene in enumerate(seeds):
  x=c[i];rate=a['throughput_bps'][i]/1e6
  row=dict(scene_seed=int(scene),episode_return=float(a['reward'][i].sum()),
      final_coverage=float(x[-1]),final_throughput_mbps=float(rate[-1]),
      mean_coverage=float(x.mean()),mean_throughput_mbps=float(rate.mean()))
  if env and {'num_uavs','max_speed','dt','uav_boundary'} <= env.keys():
   if env['uav_boundary']=='reflect' and 'effective_action_norm_mean' in a:
    row['full_flight_total_km']=float(a['effective_action_norm_mean'][i].sum()
       *env['max_speed']*env['dt']*env['num_uavs']/1000)
   elif env['uav_boundary']=='clip' and 'actual_speed_mean' in a:
    row['full_flight_total_km']=float(a['actual_speed_mean'][i].sum()
       *env['dt']*env['num_uavs']/1000)
  row['formation_step']=int(np.flatnonzero(x>=x[-min(100,h):].mean()-1e-12)[0]+1)
  row['early51_150_coverage']=float(x[50:min(150,h)].mean()) if h>50 else None
  row['maintain_coverage']=float(x[-min(100,h):].mean()-x[50:150].mean()) if h>=150 else None
  row['peak_coverage_step']=int(np.argmax(x)+1)
  if 'disconnection_ratio' in a:row['final_connected_fraction']=float(1-a['disconnection_ratio'][i,-1])
  for n in (100,50):
   size=min(n,h);tail=x[-size:];prev=x[max(0,h-size-1):-1];cur=x[max(1,h-size):]
   drops=np.maximum(0,prev-cur)
   row.update({f'last{n}_coverage':float(tail.mean()),
    f'last{n}_coverage_std_pp':float(tail.std(ddof=0)*100),
    f'last{n}_coverage_p05':float(np.quantile(tail,.05)),
    f'last{n}_throughput_mbps':float(rate[-size:].mean()),
    f'last{n}_drop_events_10pp':int((drops>=.1-1e-12).sum()),
    f'last{n}_max_drop_pp':float(drops.max(initial=0)*100)})
   if 'disconnection_ratio' in a:row[f'last{n}_connected_fraction']=float((1-a['disconnection_ratio'][i,-size:]).mean())
  threshold=.9*x[-min(100,h):].mean()
  row['time_to_90pct_own_last100']=int(np.flatnonzero(x>=threshold-1e-12)[0]+1)
  public=np.convolve((x>=.6).astype(int),np.ones(10,dtype=int),'valid') if h>=10 else np.empty(0)
  hit=np.flatnonzero(public==10)
  row['time_to_60pct_10steps']=int(hit[0]+1) if len(hit) else None
  row['not_reached_60pct_10steps']=int(not len(hit))
  for key in ('proposal_acceptance','over_capacity_fraction','multi_candidate_fraction',
              'invalidated_proposals','direct_switches','service_interruptions',
              'boundary_within_150_fraction','boundary_reflection_fraction',
              'near_hover_fraction','speed_factor_mean','uav_speed_mean','actual_speed_mean',
              'uav_nearest_neighbor_mean','uav_close_neighbor_fraction','boundary_distance_mean',
              'discovery_fraction','proposal_count','duplicate_proposals','score_mean','score_std',
              'score_saturation_fraction','movement_latent_norm_mean','movement_latent_std',
              'score_latent_std','observed_count_mean','candidate_count_mean',
              'refill_rounds','refill_proposals','refill_rejections','refill_recovered_users'):
   if key in a:row['last100_'+key]=float(a[key][i,-min(100,h):].mean())
  rows.append(row)
 return rows


def write_csv(path,rows):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 keys=list(dict.fromkeys(k for row in rows for k in row))
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def rebuild(root,comparisons_extra=(),groupings=None, *,
            plot_split='validation', plot_checkpoints=('last',), plot_action_seed=880001):
 root=Path(root);records=[];scene_rows=[];series={};provenance=[]
 for path in sorted(root.glob('*/validation/*/*/step_metrics.npz'))+sorted(root.glob('*/test/*/*/step_metrics.npz')):
  target=path.parent
  if not (target/'complete.json').exists():continue
  source=json.loads((target/'provenance.json').read_text());provenance.append(source)
  with np.load(path,allow_pickle=False) as z:
   per=episode_metrics(z['metrics'],z['names'].tolist(),z['scene_seeds'],source.get('config',{}).get('env'))
   series[(source['run_id'],source['kind'],source['split'],source['action_seed'])]=(z['metrics'].copy(),z['names'].tolist())
  critic=target/'critic_predictions.npz'
  if critic.exists():
   with np.load(critic,allow_pickle=False) as z:
    error=z['predicted']-z['mc_return']
    for i,row in enumerate(per):
     for label,sl in [('all',slice(None)),('last100',slice(-100,None)),('last20',slice(-20,None)),('last1',slice(-1,None))]:
      row['critic_rmse_'+label]=float(np.sqrt(np.mean(error[i,sl]**2)))
      row['critic_bias_'+label]=float(error[i,sl].mean())
  for row in per:scene_rows.append(dict(run_id=source['run_id'],checkpoint=source['kind'],split=source['split'],
    action_seed=source['action_seed'],online_steps=source['env_steps'],**row))
 # Average action repetitions WITHIN scenes, then bootstrap scenes.
 keys=sorted(set((r['run_id'],r['checkpoint'],r['split']) for r in scene_rows))
 per_scene={}
 for group,kind,split in keys:
  subset=[r for r in scene_rows if (r['run_id'],r['checkpoint'],r['split'])==(group,kind,split)]
  by_scene={s:[r for r in subset if r['scene_seed']==s] for s in sorted({r['scene_seed'] for r in subset})}
  metric_keys=[k for k in subset[0] if k not in ('run_id','checkpoint','split','action_seed','scene_seed','online_steps')]
  averaged={k:np.array([np.mean([r[k] for r in rows]) if all(r[k] is not None for r in rows) else np.nan
          for rows in by_scene.values()]) for k in metric_keys}
  per_scene[(group,kind,split)]=(list(by_scene),averaged)
  draws=np.random.default_rng(950001).integers(len(by_scene),size=(2000,len(by_scene)))
  summary=dict(run_id=group,checkpoint=kind,split=split,online_steps=subset[0]['online_steps'],scenes=len(by_scene),
       action_repetitions=len({r['action_seed'] for r in subset}))
  actor_parameters={p['actor_parameters'] for p in provenance
      if (p['run_id'],p['kind'],p['split'])==(group,kind,split) and 'actor_parameters' in p}
  if len(actor_parameters)==1:summary['actor_parameters']=actor_parameters.pop()
  for k,v in averaged.items():
   summary[k]=float(v.mean()) if np.isfinite(v).all() else None
   if np.isfinite(v).all():
    lo,hi=np.quantile(v[draws].mean(1),[.025,.975]);summary[k+'_ci_low']=float(lo);summary[k+'_ci_high']=float(hi)
  records.append(summary)
 write_csv(root/'metrics/unified_best_last.csv',records);write_csv(root/'metrics/per_scene_action.csv',scene_rows)
 paired=[]
 comparisons=list(comparisons_extra)
 for split in ('validation','test'):
  for kind in ('step0','best','last'):
   for left,right in comparisons:
    a=per_scene.get((left,kind,split));b=per_scene.get((right,kind,split))
    if not a or not b:continue
    if a[0]!=b[0]:raise ValueError('Unpaired scenes')
    draws=np.random.default_rng(950001).integers(len(a[0]),size=(2000,len(a[0])))
    for metric in ('last100_coverage','last50_coverage','final_coverage','last100_throughput_mbps',
                   'last50_throughput_mbps','final_throughput_mbps','last100_coverage_std_pp',
                   'last50_coverage_std_pp','last100_coverage_p05','last100_drop_events_10pp',
                   'last100_max_drop_pp','episode_return','maintain_coverage'):
     x=a[1][metric]-b[1][metric];lo,hi=np.quantile(x[draws].mean(1),[.025,.975])
     paired.append(dict(comparison=left+' - '+right,checkpoint=kind,split=split,metric=metric,
       difference=float(x.mean()),low=float(lo),high=float(hi)))
 write_csv(root/'metrics/paired_differences.csv',paired)
 atomic_json(root/'sources.json',provenance)
 render(root,records,series,groupings,plot_split,plot_checkpoints,plot_action_seed)
 return records


def render(root,records,series,groupings=None,plot_split='validation',
           plot_checkpoints=('last',),plot_action_seed=880001):
 import matplotlib.pyplot as plt
 from ..plotting import style,save_figure
 style()
 colors=['#009E73','#0072B2','#E69F00','#333333','#56B4E9','#D55E00','#806140','#777777']
 styles=['-','--','-.',':','-','--',(0,(7,2,1,2)),(0,(3,2,1,2,1,2))]
 for label,groups in (GROUPS if groupings is None else groupings).items():
  for checkpoint in plot_checkpoints:
   fig,axes=plt.subplots(1,3,figsize=(13,3.7))
   present=False
   for i,g in enumerate(groups):
    hits=[v for (name,k,s,_),v in series.items() if name==g and k==checkpoint and s==plot_split]
    if not hits:continue
    present=True
    for ax,key,scale in zip(axes,('coverage','throughput_bps','reward'),(100,1e-6,1)):
     x=np.mean([v[0][:,:,v[1].index(key)].mean(0) for v in hits],0)
     ax.plot(np.arange(1,len(x)+1),x*scale,label=g,color=colors[i%len(colors)],linestyle=styles[i%len(styles)])
     ax.set(xlabel='Environment step',ylabel=key)
   if present:
    axes[0].legend(fontsize=6);save_figure(fig,root/'figures'/label,checkpoint+'_episode_curves')
   else:plt.close(fig)
  # Separate reward/coverage and policy/critic optimization curves.
  for log,metrics in [('validation.csv',('last100_coverage','last100_throughput_bps','return','coverage')),
                      ('metrics.csv',('actor_loss','value_loss','ppo_approx_kl','ppo_clip_fraction'))]:
   fig,axes=plt.subplots(2,2,figsize=(10,6));present=False
   for i,g in enumerate(groups):
    path=root/g/'training_data'/log
    compressed=path.with_suffix('.csv.gz')
    if not path.exists() and not compressed.exists():continue
    stream=path.open() if path.exists() else gzip.open(compressed,'rt')
    with stream as f:rows=list(csv.DictReader(f))
    if not rows:continue
    present=True
    for ax,key in zip(axes.flat,metrics):
     if key in rows[0]:ax.plot([float(r['env_steps']) for r in rows],[float(r[key]) for r in rows],label=g,
       color=colors[i%len(colors)],linestyle=styles[i%len(styles)])
     ax.set(xlabel='Online joint transitions',ylabel=key)
   if present:axes.flat[0].legend();save_figure(fig,root/'figures'/label,Path(log).stem)
   else:plt.close(fig)
 # Reuse immutable trace topology helper rather than resampling trajectories.
 # Topology is handled by a dedicated simple renderer for schema stability.
 for path in root.glob(f'*/{plot_split}/*/{plot_action_seed}/trace_*.npz'):
  kind=path.parts[-3]
  if kind not in ('best','last'):continue
  with np.load(path,allow_pickle=False) as z:
   steps=[0,min(150,len(z['uav_xy'])-1),min(200,len(z['uav_xy'])-1),len(z['uav_xy'])-1]
   fig,axes=plt.subplots(1,4,figsize=(16,4))
   for ax,t in zip(axes,steps):
    u,m=z['uav_xy'][t],z['user_xy'][t]
    served=z['C'][t].any(0)
    ax.scatter(m[~served,0],m[~served,1],s=6,c='#aaaaaa',label='Unserved UE')
    ax.scatter(m[served,0],m[served,1],s=8,c='#009E73',label='Served UE')
    connected=z['B'][t].min(1)<=len(u)
    ax.scatter(u[connected,0],u[connected,1],s=26,c='#0072B2',marker='^',label='Connected UAV')
    ax.scatter(u[~connected,0],u[~connected,1],s=26,c='#333333',marker='x',label='Disconnected UAV')
    bs=z['bs_positions'];ax.scatter(bs[:,0],bs[:,1],s=65,c='#111111',marker='s',label='BS')
    for i in range(len(u)):ax.annotate(str(i),u[i],xytext=(2,2),textcoords='offset points',fontsize=5)
    for i,g in zip(*np.where(z['B'][t]==1)):
     ax.plot([u[i,0],bs[g,0]],[u[i,1],bs[g,1]],c='#0072B2',lw=.6,ls='--',alpha=.6)
    if 'A' in z:
     for i,j in zip(*np.where(np.triu(z['A'][t],1))):ax.plot(u[[i,j],0],u[[i,j],1],c='#777777',lw=.6)
    ax.set(xlim=(0,float(z['width'])),ylim=(0,float(z['height'])),
      title=f't={t}; coverage={served.mean():.1%}; online={connected.sum()}/{len(u)}',aspect='equal')
   axes[0].legend(fontsize=6,loc='lower right')
   save_figure(fig,root/'figures'/path.parts[-5],path.stem+'_'+kind)
 for path in root.glob(f'*/{plot_split}/*/{plot_action_seed}/critic_predictions.npz'):
  with np.load(path,allow_pickle=False) as z:
   fig,axes=plt.subplots(1,2,figsize=(10,3.6))
   for ax,keys in zip(axes,[('predicted','mc_return'),('predicted_average','mc_average')]):
    for k,color,ls in zip(keys,['#009E73','#0072B2'],['-','--']):
     ax.plot(np.arange(1,z[k].shape[1]+1),z[k].mean(0),color=color,linestyle=ls,label=k)
    ax.set(xlabel='State before action t',ylabel='Cumulative value' if keys[0]=='predicted' else 'Average reward')
    ax.legend()
   save_figure(fig,root/'figures'/path.parts[-5],path.parts[-3]+'_critic_mc')
