import torch
import torch.nn as nn
from torch.nn.modules.module import Module
from .normal_head import NormalHead
from .translayer import Transformer
from .vmamba import CrossMambaFusionBlock, ConcatMambaFusionBlock, MambaBlock
import numpy as np
import copy
from .Transformer import *
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.manifold import TSNE
import seaborn as sns
import pandas as pd
import matplotlib
# 设置后端为 'Agg' 以避免显示图形窗口
matplotlib.use('Agg')


class Temporal(Module):
    def __init__(self, input_size, out_size):
        super(Temporal, self).__init__()
        self.conv_1 = nn.Sequential(
            nn.Conv1d(in_channels=input_size, out_channels=out_size, kernel_size=3,
                    stride=1, padding=1),
            nn.ReLU(),
        )
    def forward(self, x):  
        x = x.permute(0, 2, 1)
        x = self.conv_1(x)
        x = x.permute(0, 2, 1)
        return x


global_var = 0

class WSAD(Module):
    def __init__(self, input_size, flag, args):
        super().__init__()

        self.flag = flag
        self.args = args
        dropout = args.dropout
        hid_dim = args.hid_dim
        self.ratio_sample = args.ratio_sample
        self.ratio_batch = args.ratio_batch
        
        self.ratios = args.ratios
        self.kernel_sizes = args.kernel_sizes

        self.normal_head = NormalHead(in_channel=512, ratios=args.ratios, kernel_sizes=args.kernel_sizes)
        self.normal_head_v = NormalHead(in_channel=512, ratios=args.ratios, kernel_sizes=args.kernel_sizes)
        self.normal_head_a = NormalHead(in_channel=512, ratios=args.ratios, kernel_sizes=args.kernel_sizes)
        # self.normal_head_f = NormalHead(in_channel=1024, ratios=[32, 64], kernel_sizes=args.kernel_sizes)
        self.embedding = Temporal(input_size,hid_dim)
        self.embedding_a = Temporal(128, hid_dim)

        self.step = 0

        self.conv1d1 = nn.Conv1d(in_channels=1024, out_channels=512, kernel_size=1, padding=0)
        self.conv1d2 = nn.Conv1d(in_channels=512, out_channels=128, kernel_size=1, padding=0)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.LeakyReLU()

        self.cross_mamba = CrossMambaFusionBlock(hidden_dim=hid_dim, mlp_ratio=0.0, d_state=4)
        self.cross_mamba_fusion = ConcatMambaFusionBlock(hidden_dim=hid_dim, mlp_ratio=0.0, d_state=4)



    def get_normal_scores(self, x, ncrops=None):
        new_x  = x.permute(0, 2, 1)
        
        outputs = self.normal_head(new_x)
        normal_scores = outputs[-1]
        xhs = outputs[:-1]
        
        if ncrops:
            b = normal_scores.shape[0] // ncrops
            normal_scores = normal_scores.view(b, ncrops, -1).mean(1)
        
        return xhs, normal_scores

    def get_normal_scores_v(self, x, ncrops=None):
        new_x = x.permute(0, 2, 1)

        outputs = self.normal_head_v(new_x)
        normal_scores = outputs[-1]
        xhs = outputs[:-1]

        if ncrops:
            b = normal_scores.shape[0] // ncrops
            normal_scores = normal_scores.view(b, ncrops, -1).mean(1)

        return xhs, normal_scores

    def get_normal_scores_a(self, x, ncrops=None):
        new_x = x.permute(0, 2, 1)

        outputs = self.normal_head_a(new_x)
        normal_scores = outputs[-1]
        xhs = outputs[:-1]

        if ncrops:
            b = normal_scores.shape[0] // ncrops
            normal_scores = normal_scores.view(b, ncrops, -1).mean(1)

        return xhs, normal_scores

    def get_normal_scores_f(self, x, ncrops=None):
        new_x = x.permute(0, 2, 1)

        outputs = self.normal_head_f(new_x)
        normal_scores = outputs[-1]
        xhs = outputs[:-1]

        if ncrops:
            b = normal_scores.shape[0] // ncrops
            normal_scores = normal_scores.view(b, ncrops, -1).mean(1)

        return xhs, normal_scores
    
    def get_mahalanobis_distance(self, feats, anchor, var, ncrops = None):
        distance = torch.sqrt(torch.sum((feats - anchor[None, :, None]) ** 2 / var[None, :, None], dim=1))
        if ncrops:
            bs = distance.shape[0] // ncrops
            # b x t
            distance = distance.view(bs, ncrops, -1).mean(1)
        return distance
    
    def pos_neg_select(self, feats, distance, ncrops):
        batch_select_ratio = self.ratio_batch
        sample_select_ratio = self.ratio_sample
        bs, c, t = feats.shape
        select_num_sample = int(t * sample_select_ratio)
        select_num_batch = int(bs // 2 * t * batch_select_ratio)
        feats = feats.view(bs, ncrops, c, t).mean(1) # b x c x t
        nor_distance = distance[:bs // 2] # b x t
        nor_feats = feats[:bs // 2].permute(0, 2, 1) # b x t x c
        abn_distance = distance[bs // 2:] # b x t
        abn_feats = feats[bs // 2:].permute(0, 2, 1) # b x t x c
        abn_distance_flatten = abn_distance.reshape(-1)
        abn_feats_flatten = abn_feats.reshape(-1, c)
        
        mask_select_abnormal_sample = torch.zeros_like(abn_distance, dtype=torch.bool)
        topk_abnormal_sample = torch.topk(abn_distance, select_num_sample, dim=-1)[1]
        mask_select_abnormal_sample.scatter_(1, topk_abnormal_sample, True)
        
        mask_select_abnormal_batch = torch.zeros_like(abn_distance_flatten, dtype=torch.bool)
        topk_abnormal_batch = torch.topk(abn_distance_flatten, select_num_batch, dim=-1)[1]
        mask_select_abnormal_batch.scatter_(0, topk_abnormal_batch, True)
        
        mask_select_abnormal = mask_select_abnormal_batch | mask_select_abnormal_sample.reshape(-1)
        select_abn_feats = abn_feats_flatten[mask_select_abnormal]
        
        num_select_abnormal = torch.sum(mask_select_abnormal)
        
        k_nor = int(num_select_abnormal / (bs // 2)) + 1
        topk_normal_sample = torch.topk(nor_distance, k_nor, dim=-1)[1]
        select_nor_feats = torch.gather(nor_feats, 1, topk_normal_sample[..., None].expand(-1, -1, c))
        select_nor_feats = select_nor_feats.permute(1, 0, 2).reshape(-1, c)
        select_nor_feats = select_nor_feats[:num_select_abnormal]
        
        return select_nor_feats, select_abn_feats

    def pos_neg_bdg_select(self, feats, distance, ncrops):
        batch_select_ratio = self.ratio_batch
        sample_select_ratio = self.ratio_sample
        bs, c, t = feats.shape
        select_num_sample = int(t * sample_select_ratio)
        select_num_batch = int(bs // 2 * t * batch_select_ratio)
        feats = feats.view(bs, ncrops, c, t).mean(1)  # b x c x t
        nor_distance = distance[:bs // 2]  # b x t
        nor_feats = feats[:bs // 2].permute(0, 2, 1)  # b x t x c
        abn_distance = distance[bs // 2:]  # b x t
        abn_feats = feats[bs // 2:].permute(0, 2, 1)  # b x t x c
        abn_distance_flatten = abn_distance.reshape(-1)
        abn_feats_flatten = abn_feats.reshape(-1, c)

        mask_select_abnormal_sample = torch.zeros_like(abn_distance, dtype=torch.bool)
        topk_abnormal_sample = torch.topk(abn_distance, select_num_sample, dim=-1)[1]
        mask_select_abnormal_sample.scatter_(1, topk_abnormal_sample, True)

        mask_select_abnormal_batch = torch.zeros_like(abn_distance_flatten, dtype=torch.bool)
        topk_abnormal_batch = torch.topk(abn_distance_flatten, select_num_batch, dim=-1)[1]
        mask_select_abnormal_batch.scatter_(0, topk_abnormal_batch, True)

        mask_select_abnormal = mask_select_abnormal_batch | mask_select_abnormal_sample.reshape(-1)
        select_abn_feats = abn_feats_flatten[mask_select_abnormal]

        num_select_abnormal = torch.sum(mask_select_abnormal)

        mask_select_bdg_sample = torch.zeros_like(abn_distance, dtype=torch.bool)
        topk_bdg_sample = torch.topk(abn_distance, select_num_sample, dim=-1, largest=False)[1]
        mask_select_bdg_sample.scatter_(1, topk_bdg_sample, True)

        mask_select_bdg_batch = torch.zeros_like(abn_distance_flatten, dtype=torch.bool)
        topk_bdg_batch = torch.topk(abn_distance_flatten, select_num_batch, dim=-1, largest=False)[1]
        mask_select_bdg_batch.scatter_(0, topk_bdg_batch, True)

        mask_select_bdg = mask_select_bdg_batch | mask_select_bdg_sample.reshape(-1)
        select_bdg_feats = abn_feats_flatten[mask_select_bdg]

        num_select_bdg = torch.sum(mask_select_bdg)

        k_nor = int(num_select_abnormal / (bs // 2)) + 1
        topk_normal_sample = torch.topk(nor_distance, k_nor, dim=-1)[1]
        select_nor_feats = torch.gather(nor_feats, 1, topk_normal_sample[..., None].expand(-1, -1, c))
        select_nor_feats = select_nor_feats.permute(1, 0, 2).reshape(-1, c)
        select_nor_feats = select_nor_feats[:num_select_abnormal]

        topk_nbdg_sample = torch.topk(nor_distance, k_nor, dim=-1, largest=False)[1]
        select_nbdg_feats = torch.gather(nor_feats, 1, topk_nbdg_sample[..., None].expand(-1, -1, c))
        select_nbdg_feats = select_nbdg_feats.permute(1, 0, 2).reshape(-1, c)
        select_nbdg_feats = select_nbdg_feats[:num_select_abnormal]

        select_bdg_feats = torch.cat((select_bdg_feats, select_nbdg_feats), 0)

        return select_nor_feats, select_abn_feats, select_bdg_feats, num_select_abnormal

    def DS_Combin(self, alpha, classes):
        """
        :param alpha: All Dirichlet distribution parameters.
        :return: Combined Dirichlet distribution parameters.
        """

        def DS_Combin_two(alpha1, alpha2, classes):
            """
            :param alpha1: Dirichlet distribution parameters of view 1
            :param alpha2: Dirichlet distribution parameters of view 2
            :return: Combined Dirichlet distribution parameters
            """
            alpha = dict()
            alpha[0], alpha[1] = alpha1, alpha2
            b, S, E, u = dict(), dict(), dict(), dict()
            for v in range(2):
                S[v] = torch.sum(alpha[v], dim=1, keepdim=True)
                E[v] = alpha[v] - 1
                b[v] = E[v] / (S[v].expand(E[v].shape))
                u[v] = classes / S[v]

            # b^0 @ b^(0+1)
            bb = torch.bmm(b[0].view(-1, classes, 1), b[1].view(-1, 1, classes))
            # b^0 * u^1
            uv1_expand = u[1].expand(b[0].shape)
            bu = torch.mul(b[0], uv1_expand)
            # b^1 * u^0
            uv_expand = u[0].expand(b[0].shape)
            ub = torch.mul(b[1], uv_expand)
            # calculate C
            bb_sum = torch.sum(bb, dim=(1, 2), out=None)
            bb_diag = torch.diagonal(bb, dim1=-2, dim2=-1).sum(-1)
            C = bb_sum - bb_diag

            # calculate b^a
            b_a = (torch.mul(b[0], b[1]) + bu + ub) / ((1 - C).view(-1, 1).expand(b[0].shape))
            # calculate u^a
            u_a = torch.mul(u[0], u[1]) / ((1 - C).view(-1, 1).expand(u[0].shape))

            # calculate new S
            S_a = classes / u_a
            # calculate new e_k
            e_a = torch.mul(b_a, S_a.expand(b_a.shape))
            alpha_a = e_a + 1
            return alpha_a

        alpha_a = DS_Combin_two(alpha[0], alpha[1], classes)
        return alpha_a

    def forward(self, f_v, f_a):
        if len(f_v.size()) == 4:
            b, n, t, d = f_v.size()
            f_v = f_v.reshape(b * n, t, d)
        else:
            b, t, d = f_v.size()
            n = 1



        f_v = self.embedding(f_v)
        f_a = self.embedding_a(f_a)

        out_v, out_a = self.cross_mamba(f_v, f_a)


        normal_feats_v, normal_scores_v = self.get_normal_scores_v(out_v, n)
        anchors_v = [bn.running_mean for bn in self.normal_head_v.bns]
        variances_v = [bn.running_var for bn in self.normal_head_v.bns]
        distances_v = [self.get_mahalanobis_distance(normal_feat, anchor, var, ncrops=n) for normal_feat, anchor, var in zip(normal_feats_v, anchors_v, variances_v)]

        normal_feats_a, normal_scores_a = self.get_normal_scores_a(out_a, n)
        anchors_a = [bn.running_mean for bn in self.normal_head_a.bns]
        variances_a = [bn.running_var for bn in self.normal_head_a.bns]
        distances_a = [self.get_mahalanobis_distance(normal_feat, anchor, var, ncrops=n) for normal_feat, anchor, var in
                       zip(normal_feats_a, anchors_a, variances_a)]


        if self.flag == "Train":
            classes = 200
        else:
            _, classes = normal_scores_v.shape
        alpha = dict()
        alpha[0] = normal_scores_v.squeeze() + 1
        alpha[1] = normal_scores_a.squeeze() + 1
        alpha_f = self.DS_Combin(alpha, classes)



        alpha_v = normal_scores_v.squeeze() + 1.0  # (B,C)
        alpha_a = normal_scores_a.squeeze() + 1.0  # (B,C)
        S_v = alpha_v.sum(dim=1, keepdim=True) + 1e-8
        S_a = alpha_a.sum(dim=1, keepdim=True) + 1e-8


        S = alpha_f.sum(dim=1, keepdim=True) + 1e-8

        conf_v = S_v
        conf_a = S_a
        w_v = conf_v / (conf_v + conf_a)
        w_a = 1.0 - w_v
        w_v_exp = w_v.unsqueeze(1)
        w_a_exp = w_a.unsqueeze(1)
        av_out = w_v_exp * out_v + w_a_exp * out_a
        # av_out = out_v + out_a


        # av_out = f_v + f_a
        normal_feats, _ = self.get_normal_scores(av_out, n)
        normal_scores = alpha_f - 1
        # v_out, a_out = self.cma(f_v, f_a)

        anchors = [bn.running_mean for bn in self.normal_head.bns]
        variances = [bn.running_var for bn in self.normal_head.bns]

        distances = [self.get_mahalanobis_distance(normal_feat, anchor, var, ncrops=n) for normal_feat, anchor, var in zip(normal_feats, anchors, variances)]

        if self.flag == "Train":

            select_normals = []
            select_abnormals = []
            for feat, distance in zip(normal_feats, distances):
                select_feat_normal, select_feat_abnormal = self.pos_neg_select(feat, distance, n)
                select_normals.append(select_feat_normal[..., None])
                select_abnormals.append(select_feat_abnormal[..., None])

            bn_resutls = dict(
                anchors = anchors,
                variances = variances,
                select_normals = select_normals,
                select_abnormals = select_abnormals,
            )

            select_normals_v = []
            select_abnormals_v = []

            select_normals_a = []
            select_abnormals_a = []
            for feat_v, distance_v in zip(normal_feats_v, distances_v):
                select_feat_normal_v, select_feat_abnormal_v = self.pos_neg_select(feat_v, distance_v, n)
                select_normals_v.append(select_feat_normal_v[..., None])
                select_abnormals_v.append(select_feat_abnormal_v[..., None])

            bn_resutls_v = dict(
                anchors=anchors_v,
                variances=variances_v,
                select_normals=select_normals_v,
                select_abnormals=select_abnormals_v,
            )


            for feat, distance in zip(normal_feats_a, distances_a):
                select_feat_normal_a, select_feat_abnormal_a, select_feat_bdg_a, num_select_abnormal_a = self.pos_neg_bdg_select(feat, distance, n)
                select_normals_a.append(select_feat_normal_a[..., None])
                select_abnormals_a.append(select_feat_abnormal_a[..., None])



            bn_resutls_a = dict(
                anchors=anchors_a,
                variances=variances_a,
                select_normals=select_normals_a,
                select_abnormals=select_abnormals_a,
            )

            return {
                    'pre_normal_scores': normal_scores[0:b // 2],
                    'bn_results': bn_resutls,
                    'bn_results_v': bn_resutls_v,
                    'bn_results_a': bn_resutls_a,
                }

        else:

            distance_sum = sum(distances)

            return distance_sum * normal_scores, av_out
            # return normal_scores, av_out
