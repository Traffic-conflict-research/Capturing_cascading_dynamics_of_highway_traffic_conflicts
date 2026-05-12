# Copyright (c) Facebook, Inc. and its affiliates.

import math
import torch
import torch.nn as nn
import numpy as np
from .attention import EventTimeEncoding, L2MultiheadAttention#,MultiheadAttention
from .cnf import TimeVariableCNF, build_fc_odefunc, max_rms_norm
import torch.nn.functional as F

class SelfAttentiveODEFunc(nn.Module):

    def __init__(self, batch_i,dim, hidden_dims, aux_dim, actfn, time_offset, nblocks=2, l2_attn=False, layer_type="concat"):
        super().__init__()
        self.batch_i=batch_i
        self.dim = dim
        self.aux_dim = aux_dim
        self.time_offset = time_offset

        mid_idx = int(math.ceil(len(hidden_dims) / 2))

        self.embed_dim = hidden_dims[mid_idx]
        self.embedding = build_fc_odefunc(
            self.dim + self.aux_dim, hidden_dims[:mid_idx],
            out_dim=self.embed_dim, layer_type=layer_type, actfn=actfn, zero_init=False)

        if l2_attn:
            mha = L2MultiheadAttention
        else:
            mha = MultiheadAttention

        self.self_attns = nn.ModuleList([mha(self.embed_dim, num_heads=4) for _ in range(nblocks)])
        self.attn_actnorms = nn.ModuleList([ActNorm(self.embed_dim) for _ in range(nblocks)])
        self.fcs = nn.ModuleList([
            nn.Sequential(nn.Linear(self.embed_dim, self.embed_dim * 4), nn.Softplus(), nn.Linear(self.embed_dim * 4, self.embed_dim))
            for _ in range(nblocks)
        ])
        self.fc_actnorms = nn.ModuleList([ActNorm(self.embed_dim) for _ in range(nblocks)])
        self.attn_gates = nn.ModuleList([TanhGate() for _ in range(nblocks)])
        self.fc_gates = nn.ModuleList(TanhGate() for _ in range(nblocks))

        self.output_proj = build_fc_odefunc(self.embed_dim, hidden_dims[mid_idx:], out_dim=self.dim, layer_type=layer_type, actfn=actfn, zero_init=True)
        
    def set_shape(self, shape):
        self.shape = shape
        # self.attn_weights = []
    def _create_self_attn_mask(self, T):
        return torch.triu(torch.ones(T, T), diagonal=1)* -1e12
    def _update_attn_weights(self, attn_weights):
        self.attn_weights.append(attn_weights.detach().cpu())
       
    def forward(self, t, state, rm_nonself_grads=False):
        ###全局注意力
        T, N, _ = self.shape
        ##print('事件时刻，打印',t_TN)
        x, a = state[:, :self.dim], state[:, max(self.dim + 1, state.shape[-1] - self.aux_dim):]
        x = torch.cat([x, a], dim=-1)
        x = self.embedding(t, x)
        x = x.reshape(T, N, self.embed_dim)
        ###print('时间和状态',x.shape)
        attn_mask = self._create_self_attn_mask(T).to(x)
        #print('打印掩码',attn_mask)
        for norm0, self_attn, gate0, norm1, fc, gate1 in zip(self.attn_actnorms, self.self_attns, self.attn_gates, self.fc_actnorms, self.fcs, self.fc_gates):
            h, attn_weights = self_attn(norm0(x), attn_mask=attn_mask, rm_nonself_grads=rm_nonself_grads)
            # self._update_attn_weights(attn_weights)
            x = x + gate0(h)
            x = x + gate1(fc(norm1(x)))
        #print('注意力权重',attn_weights.mean(dim=-1).squeeze(2)[:10, :10] )
        A_np = attn_weights.detach().cpu().numpy()              # numpy.ndarray
        
        # np.save(f"/home/wangtao/下载/NSTPP/experiments/highway_merging/atten_change_kernel/attn_weights_{self.batch_i}.npy", A_np)  
        # print('注意力分数保存')
        dx = self.output_proj(t, x.reshape(-1, self.embed_dim))
        dh = torch.zeros_like(state[:, self.dim:])
        #print('注意力输出注意力输出注意力输出注意力输出---------',dx,torch.cat([dx, dh], dim=1).shape)
        return torch.cat([dx, dh], dim=1)
        

#####下面这个代码性能不佳
# class SelfAttentiveODEFunc(nn.Module):

    # def __init__(self, batch_i,dim, hidden_dims, aux_dim, actfn, time_offset,
                 # nblocks=2, l2_attn=False, layer_type="concat"):
        # super().__init__()
        # self.batch_i=batch_i
        # self.dim = dim
        # self.aux_dim = aux_dim
        # self.time_offset = time_offset

        # mid_idx = int(math.ceil(len(hidden_dims) / 2))
        # self.embed_dim = hidden_dims[mid_idx]

        # # ========== 你的原始 embedding 网络 ==========
        # self.embedding = build_fc_odefunc(
            # self.dim + self.aux_dim,
            # hidden_dims[:mid_idx],
            # out_dim=self.embed_dim,
            # layer_type=layer_type,
            # actfn=actfn,
            # zero_init=False
        # )

        # # ========== attention 选择 ==========
        # if l2_attn:
            # mha = L2MultiheadAttention
        # else:
            # mha = MultiheadAttention

        # self.self_attns = nn.ModuleList([mha(self.embed_dim, num_heads=4) for _ in range(nblocks)])
        # self.attn_actnorms = nn.ModuleList([ActNorm(self.embed_dim) for _ in range(nblocks)])

        # self.fcs = nn.ModuleList([
            # nn.Sequential(
                # nn.Linear(self.embed_dim, self.embed_dim * 4),
                # nn.Softplus(),
                # nn.Linear(self.embed_dim * 4, self.embed_dim)
            # )
            # for _ in range(nblocks)
        # ])
        # self.fc_actnorms = nn.ModuleList([ActNorm(self.embed_dim) for _ in range(nblocks)])

        # self.attn_gates = nn.ModuleList([TanhGate() for _ in range(nblocks)])
        # self.fc_gates = nn.ModuleList([TanhGate() for _ in range(nblocks)])

        # self.output_proj = build_fc_odefunc(
            # self.embed_dim,
            # hidden_dims[mid_idx:],
            # out_dim=self.dim,
            # layer_type=layer_type,
            # actfn=actfn,
            # zero_init=True
        # )

        # # ============================================================
        # # ✅ NEW: 距离先验参数（可学习）
        # # ============================================================
        # # α：先验强度（越大先验越强）
        # self.prior_strength = nn.Parameter(torch.tensor(1.0))

        # # σ_p：距离衰减范围（核带宽），用 log_sigma 学习保证 σ>0
        # self.prior_log_sigma = nn.Parameter(torch.tensor(0.0))  # 初始 σ=1

        # # 数值稳定性：避免 exp 爆炸
        # self.prior_clip = 50.0

    # def set_shape(self, shape):
        # self.shape = shape  # (T, N, ?)

    # def _create_self_attn_mask(self, T):
        # # 前瞻 mask：禁止看到未来
        # return torch.triu(torch.ones(T, T), diagonal=1) * -1e12

    # def _compute_distance_prior_multiplier(self, x_spatial):
        # """
        # x_spatial: (T, N, D=2) 真实空间位置（未 embedding）
        # return attn_multiplier: (T, T, N, 1)
        # """
        # # dist2[t,s,n] = ||x_t - x_s||^2
        # dist2 = ((x_spatial[:, None, :, :] - x_spatial[None, :, :, :]) ** 2).sum(dim=-1)  # (T,T,N)

        # sigma2 = torch.exp(2.0 * self.prior_log_sigma) + 1e-6  # scalar
        # prior_logits = -dist2 / (2.0 * sigma2)                 # (T,T,N)

        # # ✅ clip 防止 exp 溢出
        # prior_logits = torch.clamp(prior_logits, min=-self.prior_clip, max=0.0)

        # # multiplier = exp(α * prior_logits)
        # attn_multiplier = torch.exp(self.prior_strength * prior_logits).unsqueeze(-1)  # (T,T,N,1)

        # return attn_multiplier

    # def forward(self, t, state, rm_nonself_grads=False):
        # """
        # state: (T*N, dim + something)
        # """
        # T, N, _ = self.shape

        # # ============================================================
        # # ✅ NEW: 取出空间位置，构造距离衰减先验（越近越大）
        # # ============================================================
        # x_spatial = state[:, :self.dim].reshape(T, N, self.dim)          # (T,N,2)
        # attn_multiplier = self._compute_distance_prior_multiplier(x_spatial)  # (T,T,N,1)

        # # ========== 你原来的逻辑：取 x + aux ==========
        # x, a = state[:, :self.dim], state[:, max(self.dim + 1, state.shape[-1] - self.aux_dim):]
        # x = torch.cat([x, a], dim=-1)

        # # embedding
        # x = self.embedding(t, x)               # (T*N, embed_dim)
        # x = x.reshape(T, N, self.embed_dim)    # (T,N,embed_dim)

        # # causal mask
        # attn_mask = self._create_self_attn_mask(T).to(x)

        # # ============================================================
        # # ✅ Attention blocks：把 attn_multiplier 注入进去
        # # ============================================================
        # for norm0, self_attn, gate0, norm1, fc, gate1 in zip(
            # self.attn_actnorms, self.self_attns, self.attn_gates,
            # self.fc_actnorms, self.fcs, self.fc_gates
        # ):
            # h, attn_weights = self_attn(
                # norm0(x),
                # attn_mask=attn_mask,
                # rm_nonself_grads=rm_nonself_grads,
                # attn_multiplier=attn_multiplier  # ✅ NEW
            # )
            # x = x + gate0(h)
            # x = x + gate1(fc(norm1(x)))
        # A_np = attn_weights.detach().cpu().numpy()              # numpy.ndarray
        # np.save(f"/home/wangtao/下载/NSTPP/experiments/intersection/attn_weights_{self.batch_i}.npy", A_np)
        # print('保存成功')

        # # 输出 dx
        # dx = self.output_proj(t, x.reshape(-1, self.embed_dim))

        # # 其余维度不变
        # dh = torch.zeros_like(state[:, self.dim:])
        # return torch.cat([dx, dh], dim=1)


        
        
        
        
        
        
        
class SelfAttentiveCNF(nn.Module):

    time_offset = 2.0

    def __init__(self, batch_i=None,dim=2, hidden_dims=[64, 64, 64], aux_dim=0, layer_type="concat", actfn="softplus", zero_init=True, l2_attn=False, tol=1e-4, otreg_strength=0.0, lowvar_trace=True):
        super().__init__()

        self.dim = dim
        self.aux_dim = aux_dim


        mid_idx = int(math.ceil(len(hidden_dims) / 2))
        self.t_embedding_dim = hidden_dims[mid_idx]
        self.t_embedding = EventTimeEncoding(self.t_embedding_dim)

        self.odefunc = SelfAttentiveODEFunc(batch_i,dim, hidden_dims, aux_dim + self.t_embedding_dim, actfn, self.time_offset, l2_attn=l2_attn, layer_type=layer_type)
        self.cnf = TimeVariableCNF(self.odefunc, dim, tol=tol, method="dopri5",
                                   nonself_connections=lowvar_trace, energy_regularization=otreg_strength, jacnorm_regularization=otreg_strength)

        base_odefunc = build_fc_odefunc(dim=dim, hidden_dims=hidden_dims, layer_type=layer_type, actfn=actfn, zero_init=zero_init)
        self.base_cnf = TimeVariableCNF(base_odefunc, dim, tol=1e-6, method="dopri5", energy_regularization=1e-4, jacnorm_regularization=1e-4)

        self.base_dist_params = nn.Sequential(
            nn.Linear(aux_dim + self.t_embedding_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, dim * 2))
        self.base_dist_params[-1].weight.data.fill_(0)
        self.base_dist_params[-1].bias.data.fill_(0)
        #self.base_gmm=ConditionalGMMBase(aux_dim + self.t_embedding_dim,2)

    def logprob(self, event_times, spatial_locations, pet,input_mask=None, aux_state=None):
        return self._cond_logliks(event_times, spatial_locations, pet,input_mask, aux_state)

    def _cond_logliks(self, event_times, spatial_locations, pet,input_mask=None, aux_state=None):
        """
        Args:
            event_times: (N, T)
            spatial_locations: (N, T, D)
            input_mask: (N, T) or None
            aux_state: (N, T, D_a)

        Returns:
            A tensor of shape (N, T) containing the conditional log probabilities.
        """
        if input_mask is None:
            input_mask = torch.ones_like(event_times)
        assert event_times.shape == input_mask.shape
        assert event_times.shape[:2] == spatial_locations.shape[:2]
        if aux_state is not None:
            assert event_times.shape[:2] == aux_state.shape[:2]
        if aux_state is not None:
            aux_state = aux_state
        N, T, D = spatial_locations.shape
        spatial_locations = spatial_locations.clone().requires_grad_(True)
        pet = pet.clone().requires_grad_(True)       
        t_embed = self.t_embedding(event_times) / math.sqrt(self.t_embedding_dim)     
        if aux_state is not None:
            inputs = [spatial_locations,aux_state, t_embed]
        else:
            inputs = [spatial_locations, t_embed]           
        # attention layer uses (T, N, D) ordering.
        inputs = [inp.transpose(0, 1) for inp in inputs]
        norm_fn = max_rms_norm([a.shape for a in inputs])
        x = torch.cat(inputs, dim=-1)
        self.odefunc.set_shape(x.shape)    
        x = x.reshape(T * N, -1)
        
        event_times = event_times.transpose(0, 1).reshape(T * N)
        t0 = event_times + self.time_offset
        t1 = torch.zeros_like(event_times) + self.time_offset

        z, delta_logp = self.cnf.integrate(t0, t1, x, torch.zeros_like(event_times), norm=norm_fn)
        z = z[:, :self.dim]  # (T * N, D)#### |----空间----| |------aux------|  |------time emb------|，只要空间
        base_t = torch.zeros_like(event_times)
        z, delta_logp = self.base_cnf.integrate(t1, base_t, z, delta_logp)
        if aux_state is not None:
            cond_inputs = [aux_state[:, :, -self.aux_dim:], t_embed]
        else:
            cond_inputs = [t_embed]
        cond = torch.cat(cond_inputs, dim=-1)  # (N, T, -1)
        cond = torch.where(input_mask[..., None].expand_as(cond).bool(), cond, torch.zeros_like(cond))
        cond = cond.transpose(0, 1).reshape(T * N, -1)                
        z_params = self.base_dist_params(cond)
        z_mean, z_logstd = torch.split(z_params, D, dim=-1)
        logpz = gaussian_loglik(z, z_mean, z_logstd).sum(-1)
     
        # logits, means, logstd = self.base_gmm(cond)
        # logpz = gmm_loglik(z, logits, means, logstd)   # (N,)

        logpx = logpz - delta_logp  # (T * N)
        logpx = logpx.reshape(T, N).transpose(0, 1)  # (N, T)
        return torch.where(input_mask.bool(), logpx, torch.zeros_like(logpx))
        
##############这行代码是可视化使用的
    def spatial_conditional_logprob_fn(self, t, event_times, spatial_locations,pet, aux_state=None):
        """
        Args:
            t: scalar
            event_times: (T,)
            spatial_locations: (T, D)
            aux_state: (T + 1, D_a)

        Returns a function that takes locations (N, D) and returns (N,) the logprob at time t.
        """
        T, D = spatial_locations.shape

        def loglikelihood_fn(s):
            bsz = s.shape[0]
            bsz_event_times = event_times[None].expand(bsz, T)
            bsz_event_times = torch.cat([bsz_event_times, torch.ones(bsz, 1).to(bsz_event_times) * t], dim=1)
            bsz_spatial_locations = spatial_locations[None].expand(bsz, T, D)
            bsz_spatial_locations = torch.cat([bsz_spatial_locations, s.reshape(bsz, 1, D)], dim=1)

            if aux_state is not None:
                bsz_aux_state = aux_state.reshape(1, T + 1, -1).expand(bsz, -1, -1)
            else:
                bsz_aux_state = None

            return self.logprob(bsz_event_times, bsz_spatial_locations, pet,input_mask=None, aux_state=bsz_aux_state).sum(1)

        return loglikelihood_fn
        


    def vector_field_fn(self, t, event_times, spatial_locations, pet,aux_state=None):
        """
        Args:
            t: scalar tensor / float
            event_times: (T_hist,)
            spatial_locations: (T_hist, D)
            aux_state: (T_hist + 1, D_a)  # 若有，包含 query 时刻的 aux
        Returns:
            vecfield_fn(s): s is (N, D) -> returns (N, D) dx at query step conditioned on history
        """
        device = spatial_locations.device
        dtype  = spatial_locations.dtype

        t = torch.as_tensor(t, device=device, dtype=dtype).view(1)  # (1,)
        T_hist, D = spatial_locations.shape
        T_all = T_hist + 1

        # 把 event_times 和 query time 拼起来，用于 t-embedding（每个时间步都要）
        et_all = torch.cat([event_times.view(-1), t.view(1)], dim=0)  # (T_all,)
        #print('生成潜变量所需要的时间输入',et_all)
        t_embed_all = self.t_embedding(et_all.view(1, -1)) / math.sqrt(self.t_embedding_dim)  # (1, T_all, E)

        # aux_state 应该是 (T_all, D_a)，否则无法给每个时间步提供 aux
        if aux_state is not None:
            assert aux_state.shape[0] == T_all, f"aux_state should be (T_hist+1, D_a), got {aux_state.shape}"

        def vecfield_fn(s):
            bsz = s.shape[0]  # N

            # --- locations 序列: (bsz, T_all, D) ---
            hist_loc = spatial_locations.view(1, T_hist, D).expand(bsz, -1, -1)
            query_loc = s.view(bsz, 1, D)
            loc_all = torch.cat([hist_loc, query_loc], dim=1)  # (bsz, T_all, D)

            # --- per-step t-embedding: (bsz, T_all, E) ---
            te = t_embed_all.expand(bsz, -1, -1)  # (bsz, T_all, E)

            # --- per-step aux: (bsz, T_all, D_a) ---
            if aux_state is not None:
                aux_all = aux_state.view(1, T_all, -1).expand(bsz, -1, -1)
                inputs = [loc_all, aux_all, te]
            else:
                inputs = [loc_all, te]

            # attention 期望 (T, N, *)，并且要 set_shape
            x_seq = torch.cat([inp.transpose(0, 1) for inp in inputs], dim=-1)  # (T_all, bsz, dim+aux+E)
            self.odefunc.set_shape(x_seq.shape)

            # flatten 给 CNF.func：注意这里不手动加 logp，那一维 CNF 通常会内部处理
            x_flat = x_seq.reshape(T_all * bsz, -1)

            # 时间要加 offset，和训练一致
            t_eval = t + self.time_offset           
            #print('速度场的输入的时间',t_eval.shape,t_eval)
            #print('速度场的输入的状态',x_flat.shape,x_flat)
            
            dstate = self.cnf.func(t_eval, x_flat)          # (T_all*bsz, ...)
            #print('速度场的输出导数',dstate.shape,dstate)
           
            dx_flat = dstate[:, :D]                         # 取 dx
            dx_seq = dx_flat.reshape(T_all, bsz, D)         # (T_all, bsz, D)
            #print('速度场的输出导数变形',dx_seq[-1])

            return dx_seq[-1]  # 只返回 query time 的向量场 (bsz, D)

        return vecfield_fn

def diag_gaussian_loglik(z, mean, log_std):
    """
    z:      (N, D) 或 (N, K, D)
    mean:   同形状
    log_std 同形状
    return: loglik per-dim (same shape)
    """
    c = math.log(2 * math.pi)
    inv_sigma = torch.exp(-log_std)
    tmp = (z - mean) * inv_sigma
    return -0.5 * (tmp * tmp + 2 * log_std + c)

def gmm_loglik(z, logits, means, logstd):
    """
    z:      (N, D)
    logits: (N, K)
    means:  (N, K, D)
    logstd: (N, K, D)
    return: log p(z)  -> (N,)
    """
    # 扩展 z 到 (N, K, D)
    z_expand = z.unsqueeze(1)  # (N, 1, D)

    # 每个分量的 log N_k(z)
    logNk = diag_gaussian_loglik(z_expand, means, logstd).sum(-1)  # (N, K)

    # log pi_k
    logpi = torch.log_softmax(logits, dim=-1)  # (N, K)
    

    # log sum_k exp( logpi + logNk )
    return torch.logsumexp(logpi + logNk, dim=-1)  # (N,)
    
class ConditionalGMMBase(nn.Module):
    """
    改进点：
    1) shared trunk + 两个 head：logits head / params head，减少互相干扰
    2) 用 softplus 输出 std，保证正数且更稳定，再转成 logstd
    3) logits 使用 temperature tau 让 mixture 权重更平滑，防止塌缩
    """
    def __init__(self, in_dim, D, K=12, hidden=32, tau=1.5, std_min=1e-4):
        super().__init__()
        self.D = D
        self.K = K
        self.tau = tau
        self.std_min = std_min

        # ✅ shared trunk
        p = 0.1  # 0.1~0.3 之间试
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU()
        )

        # ✅ head 1: mixture weights logits
        self.head_logits = nn.Linear(hidden, K)

        # ✅ head 2: means + std params
        # 输出 K*(2D)：前 KD 是 means，后 KD 是 raw_std（用于 softplus）
        self.head_params = nn.Linear(hidden, K * (2 * D))

        # -------------------------------
        # ✅ 稳定初始化：初始接近“均匀权重 + N(0, I)”
        # -------------------------------
        nn.init.normal_(self.head_logits.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.head_logits.bias)

        nn.init.zeros_(self.head_params.weight)
        nn.init.zeros_(self.head_params.bias)

    def forward(self, cond):
        """
        cond: (N, in_dim)

        return:
            logits: (N, K)        # 未 softmax 的 logits（已除以 tau 变平滑）
            means:  (N, K, D)
            logstd: (N, K, D)     # 供 gmm_loglik 使用（内部通常 exp(-logstd)）
        """
        N = cond.shape[0]

        h = self.trunk(cond)                        # (N, hidden)

        # ✅ 温度平滑：tau>1 更平滑，tau<1 更尖锐
        logits = self.head_logits(h) / self.tau     # (N, K)

        params = self.head_params(h)                # (N, K*(2D))
        params = params.view(N, self.K, 2 * self.D)

        means = params[:, :, :self.D]               # (N, K, D)
        raw_std = params[:, :, self.D:]             # (N, K, D)

        # ✅ softplus 确保 std>0，并加一个下界 std_min 防止过小
        std = F.softplus(raw_std) + self.std_min    # (N, K, D)

        # ✅ 转成 logstd（保持你原 gmm_loglik 接口）
        logstd = torch.log(std)
        
        #print('w',logits)
        

        return logits, means, logstd
    
    
    

def gaussian_loglik(z, mean, log_std):
    mean = mean + torch.tensor(0.)
    log_std = log_std + torch.tensor(0.)
    c = torch.tensor([math.log(2 * math.pi)]).to(z)
    inv_sigma = torch.exp(-log_std)
    tmp = (z - mean) * inv_sigma
    return -0.5 * (tmp * tmp + 2 * log_std + c)

def gaussian_sample(mean, log_std):
    mean = mean + torch.tensor(0.)
    log_std = log_std + torch.tensor(0.)
    z = torch.randn_like(mean) * torch.exp(log_std) + mean
    return z


class TanhGate(nn.Module):

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return torch.tanh(self.weight) * x


class ActNorm(nn.Module):

    def __init__(self, num_features):
        super(ActNorm, self).__init__()
        self.num_features = num_features
        self.weight = nn.Parameter(torch.Tensor(num_features))
        self.bias = nn.Parameter(torch.Tensor(num_features))
        self.register_buffer('initialized', torch.tensor(0))

    def forward(self, x, logpx=None):
        if not self.initialized:
            with torch.no_grad():
                # compute batch statistics
                x_ = x.reshape(-1, x.shape[-1])
                batch_mean = torch.mean(x_, dim=0)
                batch_var = torch.var(x_, dim=0)

                # for numerical issues
                batch_var = torch.max(batch_var, torch.tensor(0.2).to(batch_var))

                self.bias.data.copy_(-batch_mean)
                self.weight.data.copy_(-0.5 * torch.log(batch_var))
                self.initialized.fill_(1)

        bias = self.bias.expand_as(x)
        weight = self.weight.expand_as(x)

        y = (x + bias) * torch.exp(weight)

        if logpx is None:
            return y
        else:
            return y, logpx - self._logdetgrad(x)

    def inverse(self, y, logpy=None):
        assert self.initialized
        bias = self.bias.expand_as(y)
        weight = self.weight.expand_as(y)

        x = y * torch.exp(-weight) - bias

        if logpy is None:
            return x
        else:
            return x, logpy + self._logdetgrad(x)

    def _logdetgrad(self, x):
        return self.weight.view(*self.shape).expand(*x.size()).contiguous().view(x.size(0), -1).sum(1, keepdim=True)

    def __repr__(self):
        return ('{name}({num_features})'.format(name=self.__class__.__name__, **self.__dict__))
        
