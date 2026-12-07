import torch
import torch.nn as nn

from .mpp_loss import MPPLoss
from .normal_loss import L2NormLoss, KLDivergenceLoss
from InfoNCE import InfoNCE



class LossComputer_AV(nn.Module):
    def __init__(self, w_normal=1., w_mpp=0.8, w_kl=0.4):
        super().__init__()
        self.w_normal = w_normal
        self.w_mpp = w_mpp
        self.w_kl = w_kl
        # self.w_mpp_v = w_mpp_v
        # self.w_mpp_a = w_mpp_a
        self.mppLoss = MPPLoss()
        self.normalLoss = L2NormLoss()
        self.kl_loss = KLDivergenceLoss()

    def forward(self, result, w_mpp_v, w_mpp_a):
        loss = {}

        pre_normal_scores = result['pre_normal_scores']
        normal_loss = self.normalLoss(pre_normal_scores)
        loss['normal_loss'] = normal_loss

        kl_loss = self.kl_loss(pre_normal_scores)
        loss['kl_loss'] = kl_loss


        anchors          = result['bn_results']['anchors']
        variances        = result['bn_results']['variances']
        select_normals   = result['bn_results']['select_normals']
        select_abnormals = result['bn_results']['select_abnormals']

        mpp_loss = self.mppLoss(anchors, variances, select_normals, select_abnormals)
        loss['mpp_loss'] = mpp_loss

        anchors_v = result['bn_results_v']['anchors']
        variances_v = result['bn_results_v']['variances']
        select_normals_v = result['bn_results_v']['select_normals']
        select_abnormals_v = result['bn_results_v']['select_abnormals']
        mpp_loss_v = self.mppLoss(anchors_v, variances_v, select_normals_v, select_abnormals_v)
        loss['mpp_loss_v'] = mpp_loss_v

        anchors_a = result['bn_results_a']['anchors']
        variances_a = result['bn_results_a']['variances']
        select_normals_a = result['bn_results_a']['select_normals']
        select_abnormals_a = result['bn_results_a']['select_abnormals']
        mpp_loss_a = self.mppLoss(anchors_a, variances_a, select_normals_a, select_abnormals_a)
        loss['mpp_loss_a'] = mpp_loss_a

        w_normal_eff = self.w_normal
        w_mpp_eff = self.w_mpp
        w_kl_eff = self.w_kl
        w_mpp_v_eff = w_mpp_v
        w_mpp_a_eff = w_mpp_a

        total = (
                w_normal_eff * normal_loss
                + w_kl_eff * kl_loss
                + w_mpp_eff * mpp_loss
                + w_mpp_v_eff * mpp_loss_v
                + w_mpp_a_eff * mpp_loss_a
        )

        #unpair loss
        # cmals = InfoNCE(negative_mode='unpaired')
        #
        # loss['loss_a2v_a2b'] = cmals(select_abnormals_a[1].squeeze(), select_abnormals_v[1].squeeze(), select_bdgs_v[1].squeeze())
        # loss['loss_a2v_a2n'] = cmals(select_abnormals_a[1].squeeze(), select_abnormals_v[1].squeeze(), select_normals_v[1].squeeze())
        # loss['loss_v2a_a2b'] = cmals(select_abnormals_v[1].squeeze(), select_abnormals_a[1].squeeze(), select_bdgs_a[1].squeeze())
        # loss['loss_v2a_a2n'] = cmals(select_abnormals_v[1].squeeze(), select_abnormals_a[1].squeeze(), select_normals_a[1].squeeze())
        #
        # loss['total_loss'] = normal_loss + w_mpp_v * loss['loss_a2v_a2b'] + w_mpp_v * loss['loss_a2v_a2n'] + w_mpp_a * loss['loss_v2a_a2b'] + w_mpp_a * loss['loss_v2a_a2n']
        # return loss['total_loss'], loss

        # 3 mpp + ce
        # loss['total_loss'] = self.w_normal * normal_loss + self.w_mpp * mpp_loss + w_mpp_v * mpp_loss_v + w_mpp_a * mpp_loss_a
        loss['total_loss'] = total
        return loss['total_loss'], loss

        #only ce
        # pre_normal_scores_v = result['pre_normal_scores_v']
        # normal_loss_v = self.normalLoss(pre_normal_scores_v)
        # pre_normal_scores_a = result['pre_normal_scores_a']
        # normal_loss_a = self.normalLoss(pre_normal_scores_a)
        # loss['total_loss'] = normal_loss + normal_loss_v + normal_loss_a
        # return loss['normal_loss'], loss