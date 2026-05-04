import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold  
from matplotlib import pyplot as plt
from tqdm import tqdm
import pandas as pd

import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import torch.optim as optim
print (np.__version__)
print (pd.__version__)
print (torch.__version__)
from scipy.stats import spearmanr
from scipy.stats import pearsonr

class MLP_3L(torch.nn.Module):
    def __init__(self, in_channels = 2):
        super().__init__()
        self.in_channels = in_channels
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, 16),  # hidden dimension
            nn.ReLU(),
            nn.Linear(16,4),
            nn.ReLU(),
            nn.Linear(4, 1)   # final single output for the event
        )

    def forward(self, x):
        x = self.mlp(x)
        return x

def _pairs_from_loader(model, criterion, dl, device):
    model.eval()
    ys, yhats = [], []
    loss_sum, n = 0.0, 0
    with torch.no_grad():
        for xb, yb in dl:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            y_pred = model(xb)
            loss = criterion(y_pred.view_as(yb), yb)

            ys.append(yb.detach())
            yhats.append(y_pred.detach().view_as(yb))

            bs = yb.size(0)
            loss_sum += float(loss) * bs
            n += bs

    # (N,) tensors
    y_all    = torch.cat(ys, dim=0).view(-1).cpu()
    yhat_all = torch.cat(hhats := yhats, dim=0).view(-1).cpu()

    # [[y0, yhat0], [y1, yhat1], ...] as a Python list
    y_yhat_list = [[float(y_all[i]), float(yhat_all[i])] for i in range(y_all.numel())]
    mean_loss = loss_sum / max(n, 1)
    return mean_loss, y_yhat_list


def train(model, optimizer, criterion, train_id, x, y, epochs):
    model.train()
    train_loss = []
    batch_size = 256

    x_sub = torch.from_numpy(x[train_id]).float()
    y_sub = torch.tensor(y[train_id], dtype=torch.float32)
    ds   = TensorDataset(x_sub, y_sub)
    dl   = DataLoader(ds, batch_size=batch_size, shuffle=True,
                      pin_memory=(device.type=="cuda"), drop_last=False)

    for epoch in tqdm(range(epochs), desc="Training Epochs"):
        epoch_loss, n = 0.0, 0
        for xb, yb in dl:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            
            optimizer.zero_grad(set_to_none=True)
            y_pred = model(xb)
            # make shapes compatible: (B,1) vs (B,)
            loss = criterion(y_pred.view_as(yb), yb)
            loss.backward()
            optimizer.step()

            bs = yb.size(0)
            epoch_loss += loss.detach().float().item() * bs
            n += bs
        train_loss.append(epoch_loss / n)

    dl_tr_eval = DataLoader(ds, batch_size=4096, shuffle=False,
                            pin_memory=(device.type=="cuda"))
    _, y_yhat = _pairs_from_loader(model, criterion, dl_tr_eval, device)
    return train_loss, y_yhat

def evaluate(model, criterion, test_id, x, y):
    model.eval()
        
    x_sub = torch.from_numpy(x[test_id]).float()
    y_sub = torch.tensor(y[test_id], dtype=torch.float32)
    ds = TensorDataset(x_sub, y_sub)
    dl = DataLoader(ds, batch_size=4096, shuffle=False,
                         pin_memory=(device.type=="cuda"))
    
    mean_loss, y_yhat = _pairs_from_loader(model, criterion, dl, device)
    return mean_loss, y_yhat

kf = KFold(n_splits=5, shuffle=True, random_state=42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
criterion = nn.MSELoss()
Epochs = 3000
BandWidth = [12]

Data_ori = pd.read_csv('../Data/Simulation/Mar16/XGRF_Y_df.csv')
plt.imshow(Data_ori['X3'].values.reshape(50,50))

def add_noise(S, SNR):
    S = np.array(S,dtype = float)
    n = int(np.sqrt(S.shape[0]))
    S = S.reshape(n,n)
    lo, hi = np.quantile(S, (0.025,0.975))
    S_mid = S[(S>=lo)&(S<=hi)]
    var_S = np.var(S_mid)

    # var_S = np.var(S)
    
    sigma_noise = np.sqrt(var_S/SNR)
    eps = np.random.normal(0, scale = sigma_noise, size =(n,n))
    return (S+eps).reshape(-1)

lin_set = ['NoL', 'L']
noise_set = np.arange(1,6,0.5)
het_set = ['NoHet','Het']
beta_col = ['b_x1', 'b_x2','b_x3']
x_all = ['X1','X2','X3']
x_col = x_all
y_all = ['Y_XGRF_L_NoHet','Y_XGRF_NoL_NoHet','Y_XGRF_L_Het','Y_XGRF_NoL_Het']
Data_raw = Data_ori.copy()
for fold, (train_id, test_id) in enumerate(kf.split(Data_ori.index)):
    # if fold == 1:
    #     break
    train_set = Data_ori.iloc[train_id].copy()
    x_mu  = train_set[x_all].mean(axis=0)                
    x_sig = train_set[x_all].std(axis=0, ddof=0) 
    y_mu  = train_set[y_all].mean(axis=0)                
    y_sig = train_set[y_all].std(axis=0, ddof=0) 
    
    tmp_Data_raw = Data_ori.copy()
    Data_raw[x_all] = (tmp_Data_raw[x_all] - x_mu) / x_sig
    Data_raw[y_all] = (tmp_Data_raw[y_all] - y_mu) / y_sig
    for y_field in y_all:
        Data_raw[f'{y_field}_K{fold}'] = Data_raw[y_field]

    for bd in BandWidth:
        for linearity in range(2):
            for nos in noise_set:
                for x_filed in x_all:
                    Data_raw[x_filed] = add_noise(Data_raw[x_filed],nos)
                noise = int(nos*10)
                for hetero in range(2):
                    # print ([fold, bd, linearity, auto_cor, hetero])
                    # if (linearity != 0) or (auto_cor !=1) or (hetero !=0):                    
                    #     continue
                    # if linearity == 1:
                    #     continue
                    if fold == 4:
                        print (f'[K{fold}, BD {bd}, {lin_set[linearity]}, Nos_{noise}, {het_set[hetero]}]')
            
                    y_col = [f'Y_XGRF_{lin_set[linearity]}_{het_set[hetero]}']
                    x, y = Data_raw[x_col].to_numpy(dtype=np.float32), Data_raw[y_col].to_numpy(dtype=np.float32).ravel()

                    model = MLP_3L(in_channels=len(x_col)).to(device)
                    optimizer = optim.Adam(model.parameters(), lr=5e-4)
                    print ('Cross_Val:', fold)

                    [train_loss,y_yhat_train] = train(model, optimizer, criterion, train_id, x, y, Epochs)
                    y_yhat_train = np.array(y_yhat_train)
                    Data_raw.loc[train_id,f'yhat_XGRF{fold}_{lin_set[linearity]}_Nos_{noise}_{het_set[hetero]}_bd{bd}'] = y_yhat_train[:,1]
                    Data_raw.loc[train_id, f'KF_{fold}'] = 1
                    # np.save('../Loss/Jan20/MLP_64_16/' + f'y_yhat_train_{experiment_name}_K{fold}.npy', y_yhat_train)
                    # np.save('../Loss/Jan20/MLP_64_16/' + f'Loss_train_{experiment_name}_K{fold}.npy', np.array(train_loss))
                    # Evaluation
                    [test_loss, y_yhat_test] = evaluate(model, criterion, test_id, x, y)
                    y_yhat_test = np.array(y_yhat_test)
                    Data_raw.loc[test_id,f'yhat_XGRF{fold}_{lin_set[linearity]}_Nos_{noise}_{het_set[hetero]}_bd{bd}'] = y_yhat_test[:,1]
                    Data_raw.loc[test_id, f'KF_{fold}'] = 0
                    # np.save('../Loss/Jan20/MLP_64_16/' + f'y_yhat_test_{experiment_name}_K{fold}.npy', y_yhat_test)
                    # np.save('../Loss/Jan20/MLP_64_16/' + f'Loss_test_{experiment_name}_K{fold}.npy', np.array(test_loss))
                    