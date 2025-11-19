import torch
from torch import nn
from otherlayers import *
import numpy as np
from torch_geometric.nn import GCNConv
import torch.nn.functional as F


class MAGPI (nn.Module):
    def __init__(self, m_emd, d_emd, mdi):
        super(MAGPI, self).__init__()
        self.Xm = m_emd
        self.Xd = d_emd
        self.md_supernode = mdi

    def forward(self, sim_data, train_data):
        Em = self.Xm(sim_data)
        Ed = self.Xd(sim_data)
        mFea, dFea = pro_data(train_data, Em, Ed)
        pre_asso = self.md_supernode(mFea, dFea)
        return pre_asso


def pro_data(data, em, ed):
    edgeData = torch.as_tensor(data, dtype=torch.long).t()
    m_index = edgeData[0]
    d_index = edgeData[1]
    Em = torch.index_select(em, 0, m_index)
    Ed = torch.index_select(ed, 0, d_index)
    return Em, Ed



class EmbeddingM(nn.Module):
    def __init__(self, args):
        super(EmbeddingM, self).__init__()
        self.args = args
        # 使用 GCNConv 替代 SAGEConv
        self.gcn_x1_f = GCNConv(self.args.fm, self.args.fm)
        self.gcn_x2_f = GCNConv(self.args.fm, self.args.fm)
        self.gcn_x1_s = GCNConv(self.args.fm, self.args.fm)
        self.gcn_x2_s = GCNConv(self.args.fm, self.args.fm)
        self.gcn_x1_g = GCNConv(self.args.fm, self.args.fm)
        self.gcn_x2_g = GCNConv(self.args.fm, self.args.fm)

        C = self.args.view * self.args.gcn_layers
        self.fc1_se = nn.Linear(C, C // 4)
        self.fc2_se = nn.Linear(C // 4, C)
        self.sigmoid_se = nn.Sigmoid()

    def forward(self, data):
        device = next(self.parameters()).device
        miRNA_number = len(data['mm_f']['data_matrix'])
        x_m = torch.empty(miRNA_number, self.args.fm, device=device)
        nn.init.normal_(x_m, std=0.02)


        e_f = data['mm_f']['edges'].to(device)
        e_s = data['mm_s']['edges'].to(device)
        e_g = data['mm_g']['edges'].to(device)


        x_m_f2 = F.relu(self.gcn_x2_f(F.relu(self.gcn_x1_f(x_m, e_f)), e_f))
        x_m_s2 = F.relu(self.gcn_x2_s(F.relu(self.gcn_x1_s(x_m, e_s)), e_s))
        x_m_g2 = F.relu(self.gcn_x2_g(F.relu(self.gcn_x1_g(x_m, e_g)), e_g))


        XM = torch.cat((x_m_f2, x_m_s2, x_m_g2), 1).t()   # [3*fm, N]
        XM = XM.view(1, self.args.view, self.args.fm, -1)

        se_weight = XM.mean(dim=(2, 3), keepdim=False)    # [1, C]
        se_weight = F.relu(self.fc1_se(se_weight))
        se_weight = self.sigmoid_se(self.fc2_se(se_weight))  # [1, C]
        se_weight = se_weight.view(1, -1, 1, 1)
        XM_se = F.relu(XM * se_weight)

        x = XM_se.mean(dim=1)  # [1, fm, N]
        x = x.view(self.args.fm, miRNA_number).t()
        return x



class EmbeddingD(nn.Module):
    def __init__(self, args):
        super(EmbeddingD, self).__init__()
        self.args = args
        self.gcn_y1_t = GCNConv(self.args.fd, self.args.fd)
        self.gcn_y2_t = GCNConv(self.args.fd, self.args.fd)
        self.gcn_y1_s = GCNConv(self.args.fd, self.args.fd)
        self.gcn_y2_s = GCNConv(self.args.fd, self.args.fd)
        self.gcn_y1_g = GCNConv(self.args.fd, self.args.fd)
        self.gcn_y2_g = GCNConv(self.args.fd, self.args.fd)

        C = self.args.view * self.args.gcn_layers
        self.fc1_se = nn.Linear(C, C // 4)
        self.fc2_se = nn.Linear(C // 4, C)
        self.sigmoid_se = nn.Sigmoid()

    def forward(self, data):
        device = next(self.parameters()).device
        disease_number = len(data['dd_t']['data_matrix'])
        x_d = torch.empty(disease_number, self.args.fd, device=device)
        nn.init.normal_(x_d, std=0.02)

        e_t = data['dd_t']['edges'].to(device)
        e_s = data['dd_s']['edges'].to(device)
        e_g = data['dd_g']['edges'].to(device)

        y_d_t2 = F.relu(self.gcn_y2_t(F.relu(self.gcn_y1_t(x_d, e_t)), e_t))
        y_d_s2 = F.relu(self.gcn_y2_s(F.relu(self.gcn_y1_s(x_d, e_s)), e_s))
        y_d_g2 = F.relu(self.gcn_y2_g(F.relu(self.gcn_y1_g(x_d, e_g)), e_g))

        YD = torch.cat((y_d_t2, y_d_s2, y_d_g2), 1).t()  # [3*fd, N]
        YD = YD.view(1, self.args.view, self.args.fd, -1)

        se_weight = YD.mean(dim=(2, 3), keepdim=False)
        se_weight = F.relu(self.fc1_se(se_weight))
        se_weight = self.sigmoid_se(self.fc2_se(se_weight))
        se_weight = se_weight.view(1, -1, 1, 1)
        YD_se = F.relu(YD * se_weight)

        y = YD_se.mean(dim=1)
        y = y.view(self.args.fd, disease_number).t()
        return y


class GATLayer(nn.Module):

    def __init__(self, in_features, out_features, dropout=0.6, alpha=0.2):
        super(GATLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dropout = dropout
        self.alpha = alpha
        self.W = nn.Parameter(torch.empty(size=(in_features, out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        self.a = nn.Parameter(torch.empty(size=(2 * out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

    def forward(self, h, adj):
        Wh = torch.matmul(h, self.W)
        e = self._calculate_attention(Wh, adj)
        attention = F.softmax(e, dim=1)
        h_new = torch.matmul(attention, Wh)
        return h_new

    def _calculate_attention(self, Wh, adj):
        Wh_1 = Wh.repeat(1, Wh.shape[0]).view(Wh.shape[0], -1, Wh.shape[1])
        Wh_2 = Wh.repeat(Wh.shape[0], 1).view(Wh.shape[0], -1, Wh.shape[1])
        e = torch.cat([Wh_1, Wh_2], dim=-1)
        e = e.view(e.shape[0], e.shape[1], -1)
        e = e @ self.a
        e = e.squeeze(-1)
        return e


class MDI_Contrastive(nn.Module):

    def __init__(self, param):
        super(MDI_Contrastive, self).__init__()
        self.inSize = param.inSize
        self.outSize = param.outSize
        self.gatlayers = getattr(param, 'gat_layers', 1)
        self.device = param.device
        self.nodeNum = param.nodeNum
        self.hdnDropout = param.hdnDropout
        self.fcDropout = param.fcDropout
        self.maskMDI = param.maskMDI
        self.sigmoid = nn.Sigmoid()
        self.relu1 = nn.ReLU()
        self.relu2 = nn.LeakyReLU()

        self.nodeEmbedding = BnodeEmbedding(
            torch.tensor(np.random.normal(size=(max(self.nodeNum, 0), self.inSize)), dtype=torch.float32),
            dropout=self.hdnDropout).to(self.device)

        self.nodeGAT = GATLayer(self.inSize, self.outSize, dropout=self.hdnDropout).to(self.device)
        self.fcLinear = MLP(self.outSize, 1, dropout=self.fcDropout, actFunc=self.relu1).to(self.device)
        self.temperature = getattr(param, 'temperature', 0.1)

    def forward(self, em, ed):
        xm = em.unsqueeze(1)
        xd = ed.unsqueeze(1)

        if self.nodeNum > 0:
            node = self.nodeEmbedding.dropout2(
                self.nodeEmbedding.dropout1(self.nodeEmbedding.embedding.weight)
            ).repeat(len(xd), 1, 1)

            node = torch.cat([xm, xd, node], dim=1)

            nodeDist = torch.cdist(node, node, p=2)
            cosNode = 1 / (1 + nodeDist)
            cosNode = self.relu2(cosNode)

            eye = torch.eye(node.shape[1], dtype=torch.float32, device=node.device).repeat(len(xm), 1, 1)
            cosNode = cosNode * (1 - eye) + eye

            if self.maskMDI:
                cosNode[:, 0, 1] = cosNode[:, 1, 0] = 0

            D = torch.eye(node.shape[1], dtype=torch.float32, device=node.device).repeat(len(xm), 1, 1)
            D[:, range(node.shape[1]), range(node.shape[1])] = 1 / (torch.sum(cosNode, dim=2) ** 0.5)
            pL = torch.matmul(torch.matmul(D, cosNode), D)

            node_embed = self.nodeGAT(node, pL)
        else:
            node_embed = (xm * xd).squeeze(dim=1)

        node_embed = self.fcLinear(node_embed)
        return node_embed

    def contrastive_loss(self, node_embed_1, node_embed_2):
        z1 = F.normalize(node_embed_1, dim=-1)
        z2 = F.normalize(node_embed_2, dim=-1)
        logits = torch.matmul(z1, z2.t()) / self.temperature
        labels = torch.arange(z1.size(0), device=z1.device)
        return F.cross_entropy(logits, labels)
