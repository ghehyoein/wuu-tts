"""Evaluate speech tokens with a learned reference attention bank for this fixed voice."""
from pathlib import Path
import json,sys
HERE=Path(__file__).resolve().parent
RUN=HERE/'stream-fit/repair-student'
RELEASE=HERE/'stream-model/repair-attention'
PREFIX=405
TICKS=(0,1,2,4,8,18,40)

def model_source():
    import torch
    base=HERE.parents[1]/'outputs/低柔自然ARM64加速/VoiceStudio'
    sys.path.insert(0,str(base))
    from munch import munchify
    from modules.diffusion_transformer import DiT
    d=DiT(munchify(json.loads((base/'models/dit.json').read_text('utf8')))).eval()
    d.setup_caches(1,8192)
    d.load_state_dict(torch.load(base/'models/estimator.pth',map_location='cpu',weights_only=True))
    d.style_as_token=int(d.style_as_token)
    d.time_as_token=int(d.time_as_token)
    for block in d.transformer.layers:block.attention.unmasked_full_utterance=True
    return d

def recurrent_states(record):
    z=record['noise'].copy()
    for i,(a,b) in enumerate(zip(TICKS,TICKS[1:])):
        yield i,z
        v=record['velocity'][i]
        if i:
            v=v+max(0.,b-a-1)/(2*(a-TICKS[i-1]))*(v-record['velocity'][i-1])
        z=z+(b-a)/40*v

def summary(cond):
    import numpy as np
    groups=np.array_split(cond,3)
    return np.r_[np.log(len(cond)),cond.mean(0),cond.std(0),*[p.mean(0)[::8] for p in groups]].astype('f4')

def pack_inputs(cond,state):
    import numpy as np
    from flow_native import fixed
    p=fixed()
    n,m=len(cond),p['prompt'].shape[2]
    z=np.zeros((1,80,m+n),'f4')
    z[0,:,m:]=state.T
    prompt=np.zeros_like(z)
    prompt[:,:,:m]=p['prompt']
    def pair(x):return np.concatenate((x,np.zeros_like(x)))
    return z,pair(prompt),pair(p['style']),pair(np.concatenate((p['prompt_cond'],cond[None]),axis=1))

def specialized(d,branches=2):
    import math,torch
    from torch import nn
    from modules.diffusion_transformer import apply_rotary_emb
    class SpeechField(nn.Module):
        def __init__(self):
            super().__init__()
            self.d=d
        def forward(self,z,prompt,style,cond,tm,bank,bias):
            length=z.shape[-1]
            x=z.repeat(branches,1,1).transpose(1,2)
            style_frames=style[:,None,:].expand(-1,length,-1)
            h=d.cond_x_merge_linear(torch.cat((x,prompt.transpose(1,2),d.cond_projection(cond),style_frames),-1))
            t=d.t_embedder(tm)
            ctxt=t.unsqueeze(1)
            rot=d.transformer.freqs_cis[PREFIX:PREFIX+length]
            skips=[]
            for i,block in enumerate(d.transformer.layers):
                if i in d.transformer.layers_receive_skip:
                    h=block.skip_in_linear(torch.cat((h,skips.pop()),-1))
                att=block.attention
                q,k,v=att.wqkv(block.attention_norm(h,ctxt)).chunk(3,-1)
                q=apply_rotary_emb(q.reshape(branches,length,8,64),rot).transpose(1,2)
                k=apply_rotary_emb(k.reshape(branches,length,8,64),rot).transpose(1,2)
                v=v.reshape(branches,length,8,64).transpose(1,2)
                prefix_k,prefix_v=bank[i,0],bank[i,1]
                prefix_score=(q@prefix_k.transpose(-2,-1))*.125+bias
                local_score=(q@k.transpose(-2,-1))*.125
                weights=torch.softmax(torch.cat((prefix_score,local_score),dim=-1),dim=-1)
                values=torch.cat((prefix_v,v),dim=-2)
                attended=(weights@values).transpose(1,2).reshape(branches,length,512)
                h=h+att.wo(attended)
                h=h+block.feed_forward(block.ffn_norm(h,ctxt))
                if i in d.transformer.layers_emit_skip:skips.append(h)
            h=d.skip_linear(torch.cat((d.transformer.norm(h,ctxt),x),-1))
            y=d.conv1(h).transpose(1,2)
            mask=torch.ones_like(y[:,:1])
            y=d.wavenet(y,mask,g=d.t_embedder2(tm).unsqueeze(2)).transpose(1,2)+d.res_projection(h)
            y=d.conv2(d.final_layer(y,t).transpose(1,2))
            return (y if branches==1 else 1.7*y[:1]-.7*y[1:])[:,:,20:]
    return SpeechField().eval()
