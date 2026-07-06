import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init

import dgl
import dgl.sparse as dglsp
from dgl.nn.pytorch import GraphConv
from dgl.nn.pytorch.conv import ChebConv




def hypergraph_laplacian(H):
    ###########################################################
    # (HIGHLIGHT) Compute the Laplacian with Sparse Matrix API
    ###########################################################
    d_V = H.sum(1)  # node degree
    d_E = H.sum(0)  # edge degree
    D_V_invsqrt = dglsp.diag(d_V**-0.5)  # D_V ** (-1/2)
    D_E_inv = dglsp.diag(d_E**-1)  # D_E ** (-1)
    return D_V_invsqrt @ H, D_E_inv, H.T, D_V_invsqrt


class HypergraphAttention(nn.Module):
    """Hypergraph Attention module as in the paper
    `Hypergraph Convolution and Hypergraph Attention
    <https://arxiv.org/pdf/1901.08150.pdf>`_.
    """

    def __init__(self, in_size, out_size, n_edges):
        super().__init__()

        self.P = nn.Linear(in_size, out_size).to('cuda')
        self.P_edge = nn.Linear(in_size, out_size).to('cuda')
        self.a = nn.Linear(out_size * 2, 1).to('cuda')
        # self.W = torch.eye(n_edges, dtype=torch.float32, requires_grad=True).to('cuda')
        # self.W = nn.Parameter(torch.ones((n_edges, n_edges),dtype=torch.float32), requires_grad=True).to('cuda')
            # torch.eye(n_edges, dtype=torch.float32, requires_grad=True).to('cuda')
        self.W = dglsp.identity((n_edges, n_edges)).to('cuda')
    def forward(self, H, X, X_edges):
        shape_X=X.shape
        shape_X_edges = X_edges.shape
        X = torch.reshape(X,(-1, X.shape[3]))
        Z = torch.reshape(self.P(X), (shape_X[2],-1))
        X_edges = torch.reshape(X_edges, (-1, X_edges.shape[3]))
        Z_edges = torch.reshape(self.P_edge(X_edges), (shape_X[2], -1))
        w=Z[H.row].shape[0]
        sim = self.a(torch.cat((torch.reshape(Z[H.row], (shape_X[0], shape_X[1], -1, shape_X[3])),
                      torch.reshape(Z_edges[H.col], (shape_X_edges[0],shape_X_edges[1],-1,shape_X_edges[3]))), 3))
        sim = F.relu(sim).squeeze(3)
        sim = torch.reshape(sim,(w,-1))
        sim = torch.mean(sim, dim=1)
        # # Reassign the hypergraph new weights.
        H_att = dglsp.val_like(H, sim)
        H_att = H_att.softmax()
        H_att, D_E_inv, HT, D_V_invsqrt = hypergraph_laplacian(H_att)
        a = H_att @ self.W
        a = (D_V_invsqrt.T @ HT.T @ D_E_inv.T @ a.T).T
        X_out = torch.reshape(a @ Z,(shape_X[0], shape_X[1], shape_X[2], -1))
        return F.relu(X_out)



class TemporalConvLayer(nn.Module):
    """Temporal convolution layer.

    arguments
    ---------
    c_in : int
        The number of input channels (features)
    c_out : int
        The number of output channels (features)
    dia : int
        The dilation size
    """

    def __init__(self, c_in, c_out, dia=1):
        super(TemporalConvLayer, self).__init__()
        self.c_out = c_out
        self.c_in = c_in
        self.conv = nn.Conv2d(
            c_in, c_out, (2, 1), 1, dilation=dia, padding=(0, 0)
        )

    def forward(self, x):
        return F.relu(self.conv(x))


class SpatioConvLayer(nn.Module):
    def __init__(self, c, Lk):  # c : hidden dimension Lk: graph matrix
        super(SpatioConvLayer, self).__init__()
        self.g = Lk
        self.gc = GraphConv(c, c, activation=F.relu)
        # self.gc = ChebConv(c, c, 3)

    def init(self):
        stdv = 1.0 / math.sqrt(self.W.weight.size(1))
        self.W.weight.data.uniform_(-stdv, stdv)

    def forward(self, x):
        x = x.transpose(0, 3)
        x = x.transpose(1, 3)
        output = self.gc(self.g, x)
        output = output.transpose(1, 3)
        output = output.transpose(0, 3)
        return F.relu(output)


class FullyConvLayer(nn.Module):
    def __init__(self, c):
        super(FullyConvLayer, self).__init__()
        self.conv = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        return self.conv(x)


class OutputLayer(nn.Module):
    def __init__(self, c, T, n):
        super(OutputLayer, self).__init__()
        self.tconv1 = nn.Conv2d(c, c, (T, 1), 1, dilation=1, padding=(0, 0))
        self.ln = nn.LayerNorm([n, c])
        self.tconv2 = nn.Conv2d(c, c, (1, 1), 1, dilation=1, padding=(0, 0))
        self.fc = FullyConvLayer(c)

    def forward(self, x):
        x_t1 = self.tconv1(x)
        x_ln = self.ln(x_t1.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        x_t2 = self.tconv2(x_ln)
        return self.fc(x_t2)


class STGCN_WAVE(nn.Module):
    def __init__(
        self, c, T, n, Lk, p, num_layers, device, control_str="TNTSTNTST"
    ):
        super(STGCN_WAVE, self).__init__()
        self.control_str = control_str  # model structure controller
        self.num_layers = len(control_str)
        self.layers = nn.ModuleList([])

        cnt = 0
        diapower = 0
        for i in range(self.num_layers):
            i_layer = control_str[i]
            if i_layer == "T":  # Temporal Layer
                self.layers.append(
                    TemporalConvLayer(c[cnt], c[cnt + 1], dia=2**diapower)
                )
                diapower += 1
                cnt += 1
            if i_layer == "S":  # Spatio Layer
                # self.layers.append(SpatioConvLayer(c[cnt], Lk))
                self.layers.append(HypergraphAttention(c[cnt], c[cnt], n))
            if i_layer == "N":  # Norm Layer
                self.layers.append(nn.LayerNorm([n, c[cnt]]))
        self.output = OutputLayer(c[cnt], T + 1 - 2 ** (diapower), n)
        for layer in self.layers:
            layer = layer.to(device)

    def forward(self, H, x):
        for i in range(self.num_layers):
            i_layer = self.control_str[i]
            if i_layer == "N":
                x = self.layers[i](x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            elif i_layer == "S":
                x = self.layers[i](H, x.permute(0,2,3,1), x.permute(0,2,3,1)).permute(0, 3, 1, 2)
            else:
                x = self.layers[i](x)
        return self.output(x)
