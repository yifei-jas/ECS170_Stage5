"""Two-layer graph convolution with the Kipf-Welling normalization rule."""
import torch
from torch import nn
from torch.nn import functional as F

from local_code.base_class.method import method


class Method_GCN(nn.Module, method):
    def __init__(self, features, classes, hidden=16, dropout=.5):
        nn.Module.__init__(self)
        method.__init__(self, 'GCN', 'Semi-supervised node classification')
        self.first = nn.Parameter(torch.empty(features, hidden))
        self.second = nn.Parameter(torch.empty(hidden, classes))
        self.dropout = dropout
        nn.init.xavier_uniform_(self.first)
        nn.init.xavier_uniform_(self.second)

    def forward(self, features, adjacency):
        x = F.dropout(features, p=self.dropout, training=self.training)
        hidden = F.relu(torch.sparse.mm(adjacency, x @ self.first))
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return torch.sparse.mm(adjacency, hidden @ self.second)
