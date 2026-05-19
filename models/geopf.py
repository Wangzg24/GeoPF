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


class GEOPF(fewshot_re_kit.framework.FewShotREModel):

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
        return circumcenter, c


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

    # Calculate the centroid
    def compute_centroid(self, v1, v2, v3):
        """
        Equal-weight centroid / barycenter of three points.
        Input: v1, v2, v3 with shape [B, N, D]
        Output: centroid with shape [B, N, D]
        """
        return (v1 + v2 + v3) / 3.0

    # Calculate the incenter
    def compute_incenter(self, v1, v2, v3, eps=1e-12):
        """
        Calculate the incenter of the triangle
        (the point equidistant from the three edges).

        Input:
            v1, v2, v3: [B, N, D]

        Output:
            incenter: [B, N, D]
            perimeter: [B, N]   # optional, mainly for compatibility
        """
        # Side lengths opposite to each vertex
        a = torch.norm(v2 - v3, dim=-1, keepdim=True)  # opposite v1, [B, N, 1]
        b = torch.norm(v1 - v3, dim=-1, keepdim=True)  # opposite v2, [B, N, 1]
        c = torch.norm(v1 - v2, dim=-1, keepdim=True)  # opposite v3, [B, N, 1]

        # Perimeter
        perimeter = a + b + c  # [B, N, 1]
        perimeter = torch.clamp(perimeter, min=eps)

        # Incenter: weighted average by opposite side lengths
        incenter = (a * v1 + b * v2 + c * v3) / perimeter  # [B, N, D]

        return incenter, perimeter.squeeze(-1)

    # Normalized triangle area
    def normalized_triangle_area(self, f1, f2, f3, eps=1e-12):
        """
        f1, f2, f3: [B, N, C]  这里 C = 2D
        return: area_norm [B, N]
        """
        a = f2 - f1  # [B, N, C]
        b = f3 - f1  # [B, N, C]

        aa = (a * a).sum(dim=-1)  # [B, N]
        bb = (b * b).sum(dim=-1)  # [B, N]
        ab = (a * b).sum(dim=-1)  # [B, N]

        area_sq = aa * bb - ab * ab
        area_sq = torch.clamp(area_sq, min=0.0)

        area_norm = torch.sqrt(area_sq) / (torch.sqrt(aa * bb) + eps)
        return area_norm

    # Minimum singular value
    def smallest_singular_value(self, f1, f2, f3):
        """
        f1, f2, f3: [B, N, C]
        return: sigma_min [B, N]
        """
        a = f2 - f1  # [B, N, C]
        b = f3 - f1  # [B, N, C]

        M = torch.stack([a, b], dim=-2)  # [B, N, 2, C]
        s = torch.linalg.svdvals(M)  # [B, N, 2]，按从大到小排列
        sigma_min = s[..., -1]  # [B, N]
        return sigma_min

    # Determine the shape of a triangle
    def classify_triangles(self,
            A: torch.Tensor,
            B: torch.Tensor,
            C: torch.Tensor,
            rel_eps: float = 1e-6,
    ):
        """
        Determine the type of triangle formed by the corresponding positions of the three point tensors [B, N, D].

        Args:
            A, B, C: shape [B, N, D]
            rel_eps: Relative tolerance to avoid floating-point errors

        Returns:
            result: dict，include
                - type_id: [B, N], 0=degenerate, 1=acute, 2=right, 3=obtuse
                - degenerate_mask: [B, N]
                - acute_mask: [B, N]
                - right_mask: [B, N]
                - obtuse_mask: [B, N]
                - sides2_sorted: [B, N, 3]，The squares of the three sides increase from small to large.
                - diff: [B, N]，c^2 - (a^2+b^2)
        """
        assert A.shape == B.shape == C.shape, "A, B, C must have the same shape"
        assert A.ndim == 3, "Input tensors must have shape [B, N, D]"

        A = A.float()
        B = B.float()
        C = C.float()

        # Square of three sides，shape [B, N]
        d_ab2 = ((A - B) ** 2).sum(dim=-1)
        d_ac2 = ((A - C) ** 2).sum(dim=-1)
        d_bc2 = ((B - C) ** 2).sum(dim=-1)

        # After sorting, we get a^2 <= b^2 <= c^2
        sides2 = torch.stack([d_ab2, d_ac2, d_bc2], dim=-1)  # [B, N, 3]
        sides2_sorted, _ = torch.sort(sides2, dim=-1)
        a2 = sides2_sorted[..., 0]
        b2 = sides2_sorted[..., 1]
        c2 = sides2_sorted[..., 2]

        # Relative threshold: Adaptive for each triangle
        scale = torch.clamp(c2, min=1.0)
        eps = rel_eps * scale

        # Degeneracy criteria:
        # 1) An edge is close to 0
        # 2) The sum of the two shorter edges is approximately equal to the longest edge (collinear degeneracy)
        degenerate_mask = (a2 <= eps) | (torch.abs((a2 + b2) - c2) <= eps)

        # Pythagorean theorem
        diff = c2 - (a2 + b2)

        right_mask = (~degenerate_mask) & (torch.abs(diff) <= eps)
        acute_mask = (~degenerate_mask) & (diff < -eps)
        obtuse_mask = (~degenerate_mask) & (diff > eps)

        # coding：0=degenerate Degeneration, 1=acute acute, 2=right right, 3=obtuse obtuse
        type_id = torch.zeros_like(a2, dtype=torch.long)
        type_id[acute_mask] = 1
        type_id[right_mask] = 2
        type_id[obtuse_mask] = 3

        return type_id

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

        # Calculate the circumference
        support_proto, c = self.compute_circumcenter(support_proto_ins, s_gol, rel_rep)
        
        # Determine if they are near-collinear (i.e., c->0)
        if torch.any(c < 1e-6):
            support_proto = (support_proto_ins + s_gol + rel_rep) / 3
        
        logits = self.__batch_dist__(support_proto, query)  # (B, total_Q, N)
        minn, _ = logits.min(-1)
        logits = torch.cat([logits, minn.unsqueeze(2) - 1], 2)  # (B, total_Q, N + 1)
        _, pred = torch.max(logits.view(-1, N + 1), 1)
        return logits, pred
