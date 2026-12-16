"""One MLP and one binary output. Gas categories are fitted on training only."""
import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
NUM=['laser_power_W','welding_speed_mm_s','lens_focal_length_mm']

def codec(frame,energy):
    p=frame[NUM].to_numpy(float);extra=p[:,0]/p[:,1] if energy else np.zeros(len(p))
    numeric=np.column_stack([p,extra]);scale=numeric.std(0,ddof=0)
    return dict(center=numeric.mean(0).tolist(),scale=np.where(scale>0,scale,1).tolist(),gas_categories=sorted(frame.shielding_gas.unique().tolist()))
def encode(frame,config,fit):
    p=frame[NUM].to_numpy(float);extra=p[:,0]/p[:,1] if config['use_line_energy'] else np.zeros(len(p))
    g=frame.shielding_gas.to_numpy(str);one=np.column_stack([g==v for v in fit['gas_categories']]).astype(float)
    return torch.tensor(np.column_stack([p,extra,one]),dtype=torch.float32)

class BinaryClassifier(nn.Module):
    def __init__(self,config,fit):
        super().__init__();self.config=config;self.codec=fit
        self.register_buffer('center',torch.tensor(fit['center'],dtype=torch.float32));self.register_buffer('scale',torch.tensor(fit['scale'],dtype=torch.float32))
        width=4+len(fit['gas_categories']);layers=[]
        for _ in range(config['hidden_layers']):layers.extend([nn.Linear(width,config['hidden_width']),nn.Tanh()]);width=config['hidden_width']
        self.trunk=nn.Sequential(*layers);self.output_layer=nn.Linear(width,1)
        for m in self.modules():
            if isinstance(m,nn.Linear):nn.init.xavier_normal_(m.weight);nn.init.zeros_(m.bias)
    def forward(self,x):return self.output_layer(self.trunk(torch.cat([(x[:,:4]-self.center)/self.scale,x[:,4:]],1))).flatten()

def balanced_bce(logit,y):
    positive=y>0;assert positive.any() and (~positive).any()
    z=F.binary_cross_entropy_with_logits(logit,y,reduction='none');return .5*(z[positive].mean()+z[~positive].mean())
def parameter_hash(model):
    h=hashlib.sha256()
    for key,value in sorted(model.named_parameters()):h.update(key.encode());h.update(value.detach().numpy().tobytes())
    return h.hexdigest()
def infer_state(state,frame):
    net=BinaryClassifier(state['config'],state['codec']);net.load_state_dict(state['state_dict']);net.eval()
    with torch.no_grad():p=torch.sigmoid(net(encode(frame,state['config'],state['codec']))).numpy()
    return p,(p>=.5).astype(int)

