# Copyright (c) Facebook, Inc. and its affiliates.

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# def update_attn_weights(attn_weights, attn_multiplier):
    # if attn_multiplier is not None:
        # attn_weights = attn_weights * attn_multiplier[..., None]
        # attn_weights = attn_weights / attn_weights.sum(1, keepdim=True)
    # return attn_weights
# def update_attn_weights(attn_weights, attn_multiplier=None):
    # """
    # 你项目里可能自带更复杂逻辑。
    # 这里提供一个最安全的默认版本：若 multiplier 存在则做乘法调整。
    # """
    # if attn_multiplier is None:
        # return attn_weights
    # return attn_weights * attn_multiplier
def update_attn_weights(attn_weights, attn_multiplier=None, eps=1e-12):
    """
    attn_weights:    (T, S, N, H)  softmax 后的注意力权重
    attn_multiplier: (T, S, N, 1) 或 (T, S, N, H)  距离先验因子（越远越小）
    
    返回:
        new_attn_weights: (T, S, N, H)  仍然保持 sum_{S}=1
    """
    if attn_multiplier is None:
        return attn_weights

    # ✅ 乘上先验（广播支持 1 -> H）
    w = attn_weights * attn_multiplier

    # ✅ 重新归一化（保证还是一个 attention 分布）
    w_sum = w.sum(dim=1, keepdim=True).clamp_min(eps)
    w = w / w_sum

    return w

class SelfonlyGradients(torch.autograd.Function):
    """
    你原来的 L2MultiheadAttention 里应该也有这个。
    这个版本的作用：forward 不变，backward 只让梯度按某种路径传播。
    这里给一个“恒等”的安全实现（保证不报错）。
    如果你项目里已有 SelfonlyGradients，请删除这个类并 import 你的版本。
    """
    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output
######my_attention
# class L2MultiheadAttention(nn.Module):
    # """
    # RBF/Gaussian kernel attention logits:

        # K(q,k) = exp( -||q-k||^2 / (2*sigma^2) )
        # logits = log K(q,k) = -||q-k||^2 / (2*sigma^2)

    # - 兼容 attn_mask: (T,T) 加到 pre-softmax logits 上
    # - 支持 rm_nonself_grads: 用 detach + 梯度替换 trick（与 L2 版一致）
    # """

    # def __init__(self, embed_dim, num_heads, init_sigma=1.0, min_sigma=1e-3):
        # super().__init__()
        # self.embed_dim = embed_dim
        # self.num_heads = num_heads
        # self.head_dim = embed_dim // num_heads
        # assert self.head_dim * num_heads == self.embed_dim, "embed_dim must be divisible by num_heads"

        # self.min_sigma = min_sigma

        # # 参数保持与你原实现一致（einsum 多头）
        # self.q_weight = nn.Parameter(torch.empty(embed_dim, num_heads, self.head_dim))
        # self.v_weight = nn.Parameter(torch.empty(embed_dim, num_heads, self.head_dim))
        # self.out_proj = nn.Linear(embed_dim, embed_dim)

        # # ✅ 每个 head 一个可学习带宽 sigma
        # # 用 log_sigma 表示，保证 sigma>0
        # log_sigma0 = math.log(max(init_sigma, min_sigma))
        # self.log_sigma = nn.Parameter(torch.ones(num_heads) * log_sigma0)

        # self._reset_parameters()

    # def _reset_parameters(self):
        # nn.init.xavier_uniform_(self.q_weight.view(self.embed_dim, self.embed_dim))
        # nn.init.xavier_uniform_(self.v_weight.view(self.embed_dim, self.embed_dim))

    # def _sigma2(self, device=None, dtype=None):
        # """
        # 返回 sigma^2: shape (1,1,1,H) 用于广播到 (T,T,N,H)
        # sigma = exp(log_sigma) + min_sigma
        # """
        # sigma = torch.exp(self.log_sigma) + self.min_sigma  # (H,)
        # sigma2 = (sigma * sigma).view(1, 1, 1, self.num_heads)  # (1,1,1,H)
        # if device is not None:
            # sigma2 = sigma2.to(device=device)
        # if dtype is not None:
            # sigma2 = sigma2.to(dtype=dtype)
        # return sigma2

    # def _squared_dist(self, q, k):
        # """
        # q,k: (T,N,H,d)
        # return squared_dist: (T,T,N,H) = ||q_t - k_s||^2
        # """
        # # ||q||^2 : (T,N,H) -> (T,1,N,H)
        # qq = torch.einsum("tbhd,tbhd->tbh", q, q).unsqueeze(1)

        # # ||k||^2 : (T,N,H) -> (1,T,N,H)
        # kk = torch.einsum("sbhd,sbhd->sbh", k, k).unsqueeze(0)

        # # q·k : (T,T,N,H)
        # qk = torch.einsum("tbhd,sbhd->tsbh", q, k)

        # return qq + kk - 2.0 * qk

    # def forward(self, x, attn_mask=None, rm_nonself_grads=False, attn_multiplier=None):
        # ####h, attn_weights = self_attn(norm0(x), attn_mask=attn_mask, rm_nonself_grads=rm_nonself_grads)
        # """
        # Args:
            # x: (T, N, D)
            # attn_mask: (T, T)  added to pre-softmax logits.
        # Returns:
            # out: (T, N, D)
            # attn_weights: (T, T, N, H)  (detach)
        # """
        # T, N, _ = x.shape

        # # q,k: (T,N,H,d)
        # q = k = torch.einsum("tbm,mhd->tbhd", x, self.q_weight)

        # # ✅ 核函数 logits = -||q-k||^2 / (2*sigma^2)
        # sigma2 = self._sigma2(device=x.device, dtype=x.dtype)  # (1,1,1,H)
        # squared_dist = self._squared_dist(q, k)                # (T,T,N,H)
        # attn_logits = -squared_dist / (2.0 * sigma2 + 1e-8)    # (T,T,N,H)

        # # mask: (T,T) -> (T,T,1,1)
        # if attn_mask is not None:
            # attn_logits = attn_logits + attn_mask[..., None, None]

        # # softmax over key dimension S => dim=1
        # attn_weights = F.softmax(attn_logits, dim=1)  # (T,S,N,H)
        # attn_weights = update_attn_weights(attn_weights, attn_multiplier)

        # # ------------- 保持你原来的 PSD/Lipschitz 结构 -------------
        # A = torch.einsum("mhd,nhd->hmn", self.q_weight, self.q_weight) / math.sqrt(self.head_dim)
        # XA = torch.einsum("tbm,hmn->tbhn", x, A)           # (T,N,H,D)
        # PXA = torch.einsum("tsbh,sbhm->tbhm", attn_weights, XA)  # (T,N,H,D)

        # # ============= rm_nonself_grads 分支（与你 L2 版一致结构）=============
        # if rm_nonself_grads:
            # q_detach = q.detach()
            # k_detach = k.detach()

            # # key-only logits: q_detach + k
            # squared_dist_keyonly = self._squared_dist(q_detach, k)
            # attn_logits_keyonly = -squared_dist_keyonly / (2.0 * sigma2 + 1e-8)

            # # query-only logits: q + k_detach
            # squared_dist_queryonly = self._squared_dist(q, k_detach)
            # attn_logits_queryonly = -squared_dist_queryonly / (2.0 * sigma2 + 1e-8)

            # # Self-only gradients trick（与原逻辑一致）
            # attn_logits_keyonly = SelfonlyGradients.apply(attn_logits_keyonly)
            # attn_logits2 = attn_logits_queryonly + (attn_logits_keyonly - attn_logits_keyonly.detach())

            # if attn_mask is not None:
                # attn_logits2 = attn_logits2 + attn_mask[..., None, None]

            # attn_weights2 = F.softmax(attn_logits2, dim=1)
            # attn_weights2 = update_attn_weights(attn_weights2, attn_multiplier)

            # # 只保留 self 的权重（对角线）
            # selfonly_mask = ~(torch.triu(torch.ones(T, T), diagonal=1) +
                              # torch.tril(torch.ones(T, T), diagonal=-1)).bool()
            # selfonly_attn_weights = attn_weights2 * selfonly_mask[..., None, None].to(attn_weights2.device)

            # # value path / state path 分离
            # PXA_vpath = torch.einsum("tsbh,sbhm->tbhm", selfonly_attn_weights.detach(), XA)
            # PXA_spath = torch.einsum("tsbh,sbhm->tbhm", attn_weights2, XA.detach())

            # modified_PXA = PXA_spath + (PXA_vpath - PXA_vpath.detach())
            # PXA = PXA.detach() + (modified_PXA - modified_PXA.detach())

        # # 输出投影
        # PXAV = torch.einsum("tbhm,mhd->tbhd", PXA, self.v_weight).reshape(T, N, self.embed_dim)
        # return self.out_proj(PXAV), attn_weights.detach()
      
   
# #########origin_attention        
class L2MultiheadAttention(nn.Module):
    """ Kim et al. "The Lipschitz Constant of Self-Attention" https://arxiv.org/abs/2006.04710 """

    def __init__(self, embed_dim, num_heads):
        super(L2MultiheadAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == self.embed_dim, "embed_dim must be divisible by num_heads"

        self.q_weight = nn.Parameter(torch.empty(embed_dim, num_heads, self.head_dim))
        self.v_weight = nn.Parameter(torch.empty(embed_dim, num_heads, self.head_dim))
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.q_weight.view(self.embed_dim, self.embed_dim))
        nn.init.xavier_uniform_(self.v_weight.view(self.embed_dim, self.embed_dim))

    def forward(self, x, attn_mask=None, rm_nonself_grads=False, attn_multiplier=None):
        """
        Args:
            x: (T, N, D)
            attn_mask: (T, T) added to pre-softmax logits.
        """

        T, N, _ = x.shape

        q = k = torch.einsum("tbm,mhd->tbhd", x, self.q_weight)
        squared_dist = (torch.einsum('tbhd,tbhd->tbh', q, q).unsqueeze(1)
                        + torch.einsum('sbhd,sbhd->sbh', k, k).unsqueeze(0)
                        - 2 * torch.einsum('tbhd,sbhd->tsbh', q, k))
        attn_logits = -squared_dist / math.sqrt(self.head_dim)
        if attn_mask is not None:
            attn_mask = attn_mask[..., None, None]
            attn_logits += attn_mask
        attn_weights = F.softmax(attn_logits, dim=1)  # (T, S, N, H)
        attn_weights = update_attn_weights(attn_weights, attn_multiplier)
        A = torch.einsum("mhd,nhd->hmn", self.q_weight, self.q_weight) / math.sqrt(self.head_dim)
        XA = torch.einsum("tbm,hmn->tbhn", x, A)
        PXA = torch.einsum("tsbh,sbhm->tbhm", attn_weights, XA)

        if rm_nonself_grads:
            # Construct self-only gradient paths wrt keys and queries.
            q_detach = q.detach()
            k_detach = k.detach()
            attn_logits_keyonly = -(torch.einsum('tbhd,tbhd->tbh', q_detach, q_detach).unsqueeze(1)
                                    + torch.einsum('sbhd,sbhd->sbh', k, k).unsqueeze(0)
                                    - 2 * torch.einsum('tbhd,sbhd->tsbh', q_detach, k)) / math.sqrt(self.head_dim)
            attn_logits_queryonly = -(torch.einsum('tbhd,tbhd->tbh', q, q).unsqueeze(1)
                                      + torch.einsum('sbhd,sbhd->sbh', k_detach, k_detach).unsqueeze(0)
                                      - 2 * torch.einsum('tbhd,sbhd->tsbh', q, k_detach)) / math.sqrt(self.head_dim)

            attn_logits_keyonly = SelfonlyGradients.apply(attn_logits_keyonly)
            attn_logits = attn_logits_queryonly + (attn_logits_keyonly - attn_logits_keyonly.detach())
            if attn_mask is not None:
                attn_logits += attn_mask
            attn_weights = F.softmax(attn_logits, dim=1)
            attn_weights = update_attn_weights(attn_weights, attn_multiplier)

            # Zero out the nonself weights.
            selfonly_mask = ~(torch.triu(torch.ones(T, T), diagonal=1) + torch.tril(torch.ones(T, T), diagonal=-1)).bool()
            selfonly_attn_weights = attn_weights * selfonly_mask[..., None, None].to(attn_weights.device)
            # Self-only gradient path wrt values.
            PXA_vpath = torch.einsum("tsbh,sbhm->tbhm", selfonly_attn_weights.detach(), XA)
            PXA_spath = torch.einsum("tsbh,sbhm->tbhm", attn_weights, XA.detach())

            modified_PXA = PXA_spath + (PXA_vpath - PXA_vpath.detach())
            PXA = PXA.detach() + (modified_PXA - modified_PXA.detach())

        PXAV = torch.einsum("tbhm,mhd->tbhd", PXA, self.v_weight).reshape(T, N, self.embed_dim)
        return self.out_proj(PXAV), attn_weights.detach()       
 

class SelfonlyGradients(torch.autograd.Function):

    @staticmethod
    def forward(ctx, attn_logits):
        return attn_logits

    @staticmethod
    def backward(ctx, grads):
        # (T, T, N, H) -> (N, H, T)
        grads = torch.diagonal(grads, dim1=0, dim2=1)
        # (N, H, T, T) -> (T, T, N, H)
        grads = torch.diag_embed(grads).permute(2, 3, 0, 1)
        return grads


class EventTimeEncoding(nn.Module):

    def __init__(self, dim):
        super(EventTimeEncoding, self).__init__()
        self.dim = dim
        div_term = torch.exp(torch.arange(0, self.dim, 2).float() * (-math.log(10000.0) / self.dim))
        self.register_buffer("div_term", div_term)

    def forward(self, event_times):
        N, T = event_times.shape
        pe = torch.zeros(N, T, self.dim).to(event_times)
        pe[:, :, 0::2] = torch.sin(event_times[..., None] * self.div_term)
        pe[:, :, 1::2] = torch.cos(event_times[..., None] * self.div_term)
        return pe

