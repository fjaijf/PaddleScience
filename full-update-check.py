"""Compare one full-model update using identical synthetic FP32 gradients."""
from pathlib import Path
import gc,json,sys,time
import numpy as np
import paddle
from omegaconf import OmegaConf
ROOT=Path('/root/baidu_98_ucast/PaddleScience-ucast-performance-20261206')
W=Path('/data2/ucast-migration/pr-performance-20261206')
sys.path.insert(0,str(ROOT/'examples/ucast'))
from ucast_optimization import HybridMuonAdamW,AdaptiveEMA
from ucast_training import load_weights
import ppsci
assert Path(ppsci.__file__).resolve().parents[1]==ROOT
paddle.set_device('gpu')
cfg=OmegaConf.load(ROOT/'examples/ucast/conf/ucast.yaml')
net=ppsci.arch.UCast(**cfg.MODEL)
load_weights(net,'/data/ucast_pretrained/ucast.pdparams')
rng=np.random.default_rng(314159)
gradients={name:rng.normal(0,0.01,size=p.shape).astype('float32') for name,p in net.named_parameters()}

def make_optimizer(fused):
    opt=HybridMuonAdamW(net,adam_lr=3e-5,muon_lr=3e-4,ns_dtype='bfloat16',gradient_clip_norm=1.0,ns_use_cinn=fused,use_fused_update=fused)
    ema=AdaptiveEMA(net,use_fused_update=fused)
    for name,p in net.named_parameters():p._set_grad_ivar(paddle.to_tensor(gradients[name],place=p.place))
    return opt,ema

def snapshot(opt,ema):
    return {'parameters':{n:p.numpy() for n,p in net.named_parameters()},'ema':{n:p.numpy() for n,p in ema.shadow.items()},'state':{n:{k:v.numpy() if isinstance(v,paddle.Tensor) else v for k,v in values.items()} for n,values in opt.state.items()}}

print('eager update',flush=True)
opt,ema=make_optimizer(False);opt.step();ema.update(net);paddle.device.synchronize()
reference=snapshot(opt,ema)
net.clear_gradients();opt=ema=None;gc.collect()
load_weights(net,'/data/ucast_pretrained/ucast.pdparams')
print('optimized update',flush=True)
opt,ema=make_optimizer(True);opt.step();ema.update(net);paddle.device.synchronize()

def compare(items,expected):
    records=[];a2=d2=0.0;unequal=0;maximum=0.0
    for name,value in items:
        a=expected[name];b=value.numpy();d=b-a
        n=int(np.count_nonzero(a!=b));m=float(np.max(np.abs(d)))
        a2+=float(np.sum(a.astype('float64')**2));d2+=float(np.sum(d.astype('float64')**2));unequal+=n;maximum=max(maximum,m)
        records.append({'name':name,'shape':list(a.shape),'unequal':n,'max_abs':m})
    return {'tensors':len(records),'unequal':unequal,'max_abs':maximum,'relative_l2':float(np.sqrt(d2/a2)) if a2 else 0.0,'records':records}
result={'model_source':str(Path(ppsci.__file__).resolve()),'scope':'One update from released weights using identical synthetic FP32 gradients, gradient clip 1, Muon NS BF16; not a backward or training-trajectory comparison','gradient_seed':314159,'parameters':compare(net.named_parameters(),reference['parameters']),'ema':compare(ema.shadow.items(),reference['ema'])}
state_items=[(n+'/'+k,v) for n,values in opt.state.items() for k,v in values.items() if isinstance(v,paddle.Tensor)]
state_ref={n+'/'+k:v for n,values in reference['state'].items() for k,v in values.items() if isinstance(v,np.ndarray)}
result['optimizer_state']=compare(state_items,state_ref)
result['step_count']=opt.step_count
(W/'full-update-check.json').write_text(json.dumps(result,indent=2))
print(json.dumps({k:({n:v for n,v in val.items() if n!='records'} if isinstance(val,dict) else val) for k,val in result.items()},indent=2),flush=True)
