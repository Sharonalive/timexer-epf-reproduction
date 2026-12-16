import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from common import ROOT, SOURCE, read_json
from data_provider.data_loader import Dataset_Custom

def official(dataset, split):
    from types import SimpleNamespace
    return Dataset_Custom(SimpleNamespace(augmentation_ratio=0), str(SOURCE/'dataset/EPF'), flag=split,
        size=[168,48,24],features='MS',data_path=dataset+'.csv',target='OT',timeenc=1,freq='h')

class Windows(Dataset):
    def __init__(self, cfg, split):
        self.ds = official(cfg['dataset'], split)
        self.cfg = cfg
        self.split = split
        n = len(pd.read_csv(SOURCE/'dataset/EPF'/ (cfg['dataset']+'.csv')))
        nt, ntest = int(.7*n), int(.2*n)
        self.start = {'train':0,'val':nt-168,'test':n-ntest-168}[split]
        self.replace = None
        if cfg['variant'] == 'random_exogenous':
            # A fixed per-seed/per-split/global-time series, reused in overlapping windows.
            rng = np.random.default_rng(np.random.SeedSequence([cfg['seed'], {'train':0,'val':1,'test':2}[split], 417]))
            self.replace = rng.uniform(0.,1.,(n,2)).astype('float32')

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x,y,xm,ym = self.ds[i]
        x = np.array(x, dtype='float32', copy=True)
        if self.cfg['variant'] == 'zero_exogenous':
            x[:,:-1] = 0.
        elif self.replace is not None:
            x[:,:-1] = self.replace[self.start+i:self.start+i+168]
        return (torch.from_numpy(x), torch.tensor(y[-24:,-1:],dtype=torch.float32),
                torch.tensor(xm,dtype=torch.float32))

def loader(cfg, split, generator=None):
    ds = Windows(cfg, split)
    return ds, DataLoader(ds, batch_size=cfg['batch_size'], shuffle=split=='train',
                         generator=generator,num_workers=0,drop_last=False,pin_memory=True)

def forecast_index(dataset):
    df = pd.read_csv(SOURCE/'dataset/EPF'/(dataset+'.csv'))
    dates = pd.to_datetime(df.date)
    start = len(df)-int(len(df)*.2)
    idx = np.arange(start,len(df)-24+1)
    return pd.DataFrame({'sample_id':np.arange(len(idx)), 'origin_time':dates.iloc[idx-1].to_numpy(),
                         'first_target_time':dates.iloc[idx].to_numpy(),'last_target_time':dates.iloc[idx+23].to_numpy()})
