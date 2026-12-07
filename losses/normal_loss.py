import torch
import torch.nn as nn
import torch.nn.functional as F

# class NormalLoss(nn.Module):
#     def __init__(self):
#         super().__init__()
#
#     def forward(self, normal_scores):
#         '''
#         normal_scores: [bs, pre_k]
#         '''
#         loss_normal = torch.norm(normal_scores, dim=1, p=2)
#
#         return loss_normal.mean()


class L2NormLoss(nn.Module):
    def __init__(self):
        """
        L2 范数损失：最小化向量的 L2 范数
        """
        super().__init__()

    def forward(self, scores):
        """
        scores: [bs, pre_k]
        返回: L2 范数的均值
        """
        l2 = torch.norm(scores, dim=1, p=2).mean()
        return l2


class KLDivergenceLoss(nn.Module):
    def __init__(self, tau=1.0, target='uniform', prior_size=None, eps=1e-12):
        """
        KL 散度损失：KL(p || q)

        tau: 温度系数，作用于 softmax(scores / tau)
        target: 目标分布类型
            - 'uniform': 与均匀分布做 KL
            - 'learned_prior': 可学习/可更新的先验（需提供 prior_size 初始化）
            - 'target_logits': 前向时传入 target_logits，与其 softmax 后的分布做 KL
        prior_size: 当 target='learned_prior' 时，需要指定类别/维度 pre_k，用于初始化先验参数
        eps: 数值稳定常数
        """
        super().__init__()
        self.tau = tau
        self.target = target
        self.eps = eps

        if self.target == 'learned_prior':
            assert prior_size is not None, "When target='learned_prior', prior_size must be provided."
            # 使用可学习的对数几率作为先验参数，更灵活；也可改为 register_buffer 保持固定
            self.prior_logits = nn.Parameter(torch.zeros(prior_size))
        else:
            self.prior_logits = None

    def forward(self, scores, target_logits=None):
        """
        scores: [bs, pre_k]
        target_logits: [bs, pre_k] 或 [1, pre_k]（可广播），当 target='target_logits' 时需要传入
        返回: KL 散度的均值
        """
        # 计算预测分布 p
        # 使用 log_softmax 更稳定；softmax 温度 tau 控制平滑度
        log_p = F.log_softmax(scores / max(self.tau, self.eps), dim=1)  # [bs, pre_k]
        p = log_p.exp()  # softmax(scores/tau)

        # 构造目标分布 q
        if self.target == 'uniform':
            pre_k = scores.size(1)
            # 均匀分布的 log 概率
            log_q = torch.full_like(log_p, fill_value=-torch.log(
                torch.tensor(pre_k, dtype=scores.dtype, device=scores.device)))
        elif self.target == 'learned_prior':
            # 将 prior_logits 变成分布（可学习全局先验）
            log_q_single = F.log_softmax(self.prior_logits, dim=0)  # [pre_k]
            log_q = log_q_single.unsqueeze(0).expand_as(log_p)
        elif self.target == 'target_logits':
            assert target_logits is not None, "target_logits must be provided when target='target_logits'."
            # 接受批或单个向量，自动广播
            if target_logits.dim() == 1:
                target_logits = target_logits.unsqueeze(0)
            log_q = F.log_softmax(target_logits.to(scores.dtype) / max(self.tau, self.eps), dim=1)
        else:
            raise ValueError(f"Unsupported target type: {self.target}")

        q = log_q.exp().clamp_min(self.eps)

        # KL(p || q) = sum p * (log p - log q)
        kl = (p * (log_p - log_q)).sum(dim=1).mean()

        return kl

# class NormalLoss(nn.Module):
#     def __init__(self, kl_weight=0.1, tau=1.0, target='uniform', prior_size=None, eps=1e-12):
#         """
#         kl_weight: KL 散度项的权重系数 λ
#         tau: 温度系数，作用于 softmax(normal_scores / tau)
#         target: 目标分布类型
#             - 'uniform': 与均匀分布做 KL
#             - 'learned_prior': 可学习/可更新的先验（需提供 prior_size 初始化）
#             - 'target_logits': 前向时传入 target_logits，与其 softmax 后的分布做 KL
#         prior_size: 当 target='learned_prior' 时，需要指定类别/维度 pre_k，用于初始化先验参数
#         eps: 数值稳定常数
#         """
#         super().__init__()
#         self.kl_weight = kl_weight
#         self.tau = tau
#         self.target = target
#         self.eps = eps
#
#         if self.target == 'learned_prior':
#             assert prior_size is not None, "When target='learned_prior', prior_size must be provided."
#             # 使用可学习的对数几率作为先验参数，更灵活；也可改为 register_buffer 保持固定
#             self.prior_logits = nn.Parameter(torch.zeros(prior_size))
#         else:
#             self.prior_logits = None
#
#     def forward(self, normal_scores, target_logits=None):
#         """
#         normal_scores: [bs, pre_k]
#         target_logits: [bs, pre_k] 或 [1, pre_k]（可广播），当 target='target_logits' 时需要传入
#         """
#         # 主体：L2 范数最小化
#         l2 = torch.norm(normal_scores, dim=1, p=2).mean()
#
#         # 计算预测分布 p
#         # 使用 log_softmax 更稳定；softmax 温度 tau 控制平滑度
#         log_p = F.log_softmax(normal_scores / max(self.tau, self.eps), dim=1)   # [bs, pre_k]
#         p = log_p.exp()  # softmax(normal_scores/tau)
#
#         # 构造目标分布 q
#         if self.target == 'uniform':
#             pre_k = normal_scores.size(1)
#             # 均匀分布的 log 概率
#             log_q = torch.full_like(log_p, fill_value=-torch.log(torch.tensor(pre_k, dtype=normal_scores.dtype, device=normal_scores.device)))
#         elif self.target == 'learned_prior':
#             # 将 prior_logits 变成分布（可学习全局先验）
#             log_q_single = F.log_softmax(self.prior_logits, dim=0)  # [pre_k]
#             log_q = log_q_single.unsqueeze(0).expand_as(log_p)
#         elif self.target == 'target_logits':
#             assert target_logits is not None, "target_logits must be provided when target='target_logits'."
#             # 接受批或单个向量，自动广播
#             if target_logits.dim() == 1:
#                 target_logits = target_logits.unsqueeze(0)
#             log_q = F.log_softmax(target_logits.to(normal_scores.dtype) / max(self.tau, self.eps), dim=1)
#         else:
#             raise ValueError(f"Unsupported target type: {self.target}")
#
#         q = log_q.exp().clamp_min(self.eps)
#
#         # KL(p || q) = sum p * (log p - log q)
#         kl = (p * (log_p - log_q)).sum(dim=1).mean()
#
#         loss = l2 + self.kl_weight * kl
#         return loss




