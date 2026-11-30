import sys,torch
from pathlib import Path
sys.path.insert(0,str(Path("work/m46-context/engine/env").resolve()))
from model import Attention,rope
torch.manual_seed(12345)
a=Attention(128,4).cuda()
x=torch.randn(2,256,128,device='cuda',requires_grad=True)
idx=torch.arange(256,device='cuda')
ang=idx[:,None]*torch.linspace(.01,1,16,device='cuda')
c,s=ang.cos(),ang.sin()
lag=idx[:,None]-idx[None,:]
y=a(x,c,s)
g=torch.autograd.grad(y.square().mean(),x)[0]
a.experiment_mask=lag>=0
z=a(x,c,s)
h=torch.autograd.grad(z.square().mean(),x)[0]
torch.testing.assert_close(y,z,atol=2.e-5,rtol=2.e-4)
torch.testing.assert_close(g,h,atol=1.e-8,rtol=1.e-3)
print('full mask vs original max logit-component diff',float((y-z).abs().max()),'gradient diff',float((g-h).abs().max()))
changed=x.detach().clone()
changed[:,0]+=10
a.experiment_mask=(lag>=0)&(lag<64)
delta=a(changed,c,s)-a(x.detach(),c,s)
assert delta[:,64:].abs().max()==0 and delta[:,:64].abs().max()>0
a.experiment_mask=lag>=0
long_delta=a(changed,c,s)-a(x.detach(),c,s)
assert long_delta[:,64:].abs().max()>0
print('remote token perturbation: local mask',float(delta[:,64:].abs().max()),'full mask',float(long_delta[:,64:].abs().max()))
