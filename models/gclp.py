import os
import sys

sys.path.append('..')
import fewshot_re_kit
import torch
from torch import autograd, optim, nn
from torch.autograd import Variable
from torch.nn import functional as F
import numpy as np
import json

import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import entropy

import networkx as nx


class GCLP(fewshot_re_kit.framework.FewShotREModel):

    def __init__(self, sentence_encoder, dot=False, relation_encoder=None, N=5, Q=1):
        fewshot_re_kit.framework.FewShotREModel.__init__(self, sentence_encoder)
        # self.fc = nn.Linear(hidden_size, hidden_size)
        self.drop = nn.Dropout()
        self.dot = dot
        self.fc1 = nn.Linear(768, 768 * 2)
        self.fc2 = nn.Linear(768 * 2, 3)

        self.relation_encoder = relation_encoder
        self.hidden_size = 768
        self.fc = nn.Linear(self.hidden_size, self.hidden_size * 2)
        
    def __dist__(self, x, y, dim):
        self.dot = False
        if self.dot:
            # print("debug!")
            return (x * y).sum(dim)
        else:
            return -(torch.pow(x - y, 2)).sum(dim)

    def __batch_dist__(self, S, Q):
        return self.__dist__(S.unsqueeze(1), Q.unsqueeze(2), 3)
        # return self.__dist__(S, Q.unsqueeze(2), 3)

    

    def compute_circumcenter(self, v1, v2, v3):
        """
        Calculate the circumcenter of the triangle (the point equidistant from the three vertices).
        Input shape: a three-vertex tensor of shape [B, N, D]
        Output circumcentered tensor of shape [B, N, D]
        """
        # Calculate edge vectors
        e1 = v2 - v1  # [B, N, D]
        e2 = v3 - v1  # [B, N, D]

        # Constructing orthogonal bases
        e1_norm = torch.norm(e1, dim=-1, keepdim=True)  # [B, N, 1]
        u = e1 / e1_norm  # [B, N, D]

        # Calculate the projection of e2 onto u.
        proj_e2_u = torch.sum(e2 * u, dim=-1, keepdim=True)  # [B, N, 1]
        v_ortho = e2 - proj_e2_u * u  # [B, N, D]
        v_norm = torch.norm(v_ortho, dim=-1, keepdim=True)  # [B, N, 1]
        v = v_ortho / v_norm  # [B, N, D]

        # Projected onto a two-dimensional plane
        a = e1_norm.squeeze(-1)  # The distance of v2 in the u direction [B, N]
        b = proj_e2_u.squeeze(-1)  # Projection of v3 in the u direction [B, N]
        c = torch.sum(e2 * v, dim=-1)  # Projection of v3 in the v direction [B, N]

        # Calculate the two-dimensional circumcenter coordinates
        c_x = a / 2  # [B, N]
        numerator = b ** 2 + c ** 2 - a * b  # [B, N]

        denominator = 2 * c 
        c_y = numerator / denominator  # [B, N]

        # Reverse projection back to the original space
        circumcenter = v1 + c_x.unsqueeze(-1) * u + c_y.unsqueeze(-1) * v  # [B, N, D]
        return circumcenter


    # Adding noise artificially
    def shuffle_n_dimension(self, x):
        """
        Shuffle the N-dimensional tensor (keeping B and D unchanged).

        parameter:
            x: Input tensor with shape [B, N, D]

        return:
            shuffled_x: The shuffled tensor, still in the shape [B, N, D]
        """
        B, N, D = x.shape
        
        idx = torch.argsort(torch.rand(B, N), dim=1)  # [B, N] Randomly shuffle global features
        # idx = torch.tensor([[0,1,2,3,3],[0,1,2,3,3]]) # noise 20% shuffle entity features
        # idx = torch.tensor([[0,1,2,4,3],[0,1,2,4,3]]) # noise 40%
        # idx = torch.tensor([[0,1,3,4,2],[0,1,3,4,2]]) # noise 60%
        # idx = torch.tensor([[0,3,1,4,2],[0,3,1,4,2]]) # noise 80%
        # idx = torch.tensor([[3,0,1,4,2],[3,0,1,4,2]]) # noise 100%

        # Expand index dimensions to match tensors
        idx = idx.unsqueeze(-1).expand(-1, -1, D)     # [B, N, D]

        # Reorder tensors by index
        return x.gather(1, idx.cuda())


    def forward(self, support, query, rel_txt, N, K, total_Q, label):
        '''
        support: Inputs of the support set.
        query: Inputs of the query set.
        N: Num of classes
        K: Num of instances for each class in the support set
        Q: Num of instances in the query set
        label: label of the query [BN]
        '''
        rel_gol, rel_loc = self.sentence_encoder(rel_txt, cat=False)  # # rel_gol [B*N, D]

        # support,  s_loc = self.sentence_encoder(support) # (B * N * K, D), where D is the hidden size
        # query,  q_loc = self.sentence_encoder(query) # (B * total_Q, D)

        support_h, support_t, s_loc, s_gol = self.sentence_encoder(
            support)  # (B * N * K, D), where D is the hidden size
        query_h, query_t, q_loc, q_gol = self.sentence_encoder(query)  # (B * total_Q, D)

        support = torch.cat((support_h, support_t), -1)
        query = torch.cat((query_h, query_t), -1)

        # Double the hidden layer is required to stitch together solids.
        support = support.view(-1, N, K, self.hidden_size * 2)  # (B, N, K, D)
        # print(query.size())
        query = query.view(-1, total_Q, self.hidden_size * 2)  # (B, total_Q, D)
        
        # support = s_gol
        # query = q_gol


        Q = int(query.size(1) / N)
        NQ = total_Q
        B = support.size(0)
        D = support.size(-1)

        support_mean = torch.mean(support, 2)
        support_proto_ins = support_mean #[B, N, D]

        rel_loc = torch.mean(rel_loc, 1)  # [B*N, D]
        rel_rep = torch.cat((rel_gol, rel_loc), -1)
        rel_rep = rel_rep.view(B, N, -1)

        s_gol = self.fc1(s_gol).view(B, N, D) # [B, N, 768 * 2]
        
        
        # Deliberate disruption, increasing noise
        # s_gol = self.shuffle_n_dimension(s_gol)
        
        query = query.view(-1, NQ, D)
        # Determine if they are collinear
        flag_col = torch.linalg.matrix_rank(torch.stack([s_gol-support_proto_ins, rel_rep-support_proto_ins])) > 1

        if flag_col:
            # Calculate the circumference
            support_proto = self.compute_circumcenter(support_proto_ins, s_gol, rel_rep)
        else:
            support_proto = (support_proto_ins + s_gol + rel_rep) / 3
        
        # support_proto = support_proto_ins + rel_rep
        

        logits = self.__batch_dist__(support_proto, query)  # (B, total_Q, N)
        minn, _ = logits.min(-1)
        logits = torch.cat([logits, minn.unsqueeze(2) - 1], 2)  # (B, total_Q, N + 1)
        _, pred = torch.max(logits.view(-1, N + 1), 1)
        return logits, pred
