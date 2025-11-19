import torch
from datapro import Simdata_pro, loading_data
from train import train_test

class Config:
    def __init__(self):
        self.datapath = './datasets'
        self.kfold = 5
        self.batchSize = 512
        self.ratio = 0.2
        self.epoch = 1
        self.gcn_layers = 2
        self.view = 3
        self.fm = 128
        self.fd = 128
        self.inSize = 128
        self.outSize = 128
        self.nodeNum = 64
        self.hdnDropout = 0.5
        self.fcDropout = 0.5
        self.maskMDI = False
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def main():
    param = Config()
    simData = Simdata_pro(param)
    train_data = loading_data(param)
    _ = train_test(simData, train_data, param, state='valid')

if __name__ == "__main__":
    main()
