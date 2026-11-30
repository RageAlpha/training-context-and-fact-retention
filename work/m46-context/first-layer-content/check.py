"""Check the first-layer counterfactuals on synthetic inputs independent of outcomes."""
import torch
from content_trial import attention, attend, attention_mask

torch.set_num_threads(2)
torch.manual_seed(20)
q,k,v=(torch.randn(2,2,512,4,dtype=torch.float64,requires_grad=True) for _ in range(3))
sp=attention_mask("split","cpu")
full=attention_mask("continuous","cpu")
scale=(torch.arange(1,257,dtype=q.dtype).clamp(max=128)/128)[:,None]
def get(mode):
    return attention(q,k,v,mode,1,sp,full,scale)
for mode,mask in (("self",full),("split",sp)):
    torch.testing.assert_close(get(mode),attend(q,k,v,attn_mask=mask))
cut=get("split")
sc=get("scale")
torch.testing.assert_close(get("forward"),sc)
torch.testing.assert_close(get("backward"),cut)
for mode in ("foreign","empty","keys","scale","foreignvalues","foreignkeys"):
    y=get(mode)
    torch.testing.assert_close(y[:,:,:256],cut[:,:,:256])
    torch.testing.assert_close(y[:,:,383:],cut[:,:,383:])
# First suffix query attends exactly one current token. Construct an independent scalar reference per head.
for mode in ("foreign","empty","keys","foreignkeys","foreignvalues","self"):
    ownk=k[0,0,129:256];ownv=v[0,0,129:256]
    pk=k[1,0,129:256] if mode in ("foreign","foreignkeys") else ownk
    pv=v[1,0,129:256] if mode in ("foreign","foreignvalues") else ownv
    if mode=="empty":pk=torch.zeros_like(pk)
    if mode in ("empty","keys"):pv=torch.zeros_like(pv)
    K=torch.cat((pk,k[0,0,256:257]));V=torch.cat((pv,v[0,0,256:257]))
    expected=((K@q[0,0,256]/2).softmax(0)[:,None]*V).sum(0)
    torch.testing.assert_close(get(mode)[0,0,256],expected)
for a,b in (("scale","backward"),("split","forward")):
    probe=torch.randn_like(cut)
    ga=torch.autograd.grad((get(a)*probe).sum(),(q,k,v))
    gb=torch.autograd.grad((get(b)*probe).sum(),(q,k,v))
    for x,y in zip(ga,gb):torch.testing.assert_close(x,y)
print("Passed masked reference, independent donor reconstruction, boundary support, and local-gradient controls")
torch.testing.assert_close(get("restore"),get("self")+(get("split")-get("keys")))
for mode in ("constant","fixed"):
    pk=torch.randn(1,2,256,4,dtype=k.dtype)
    pv=torch.randn_like(pk)
    if mode=="constant":
        pk=pk[:,:,:1]*0
        pv=pv[:,:,:1]
    def check_placeholder(keys,values):
        return attention(q,keys,values,mode,1,sp,full,scale,(pk,pv))[:,:,256:]
    changed_k=torch.cat((k[:,:,:256].flip([0,2]),k[:,:,256:]),dim=2)
    changed_v=torch.cat((v[:,:,:256].flip([0,2]),v[:,:,256:]),dim=2)
    torch.testing.assert_close(check_placeholder(k,v),check_placeholder(changed_k,changed_v))
print("Both placebo suffixes are invariant to the actual prefix keys and values")
