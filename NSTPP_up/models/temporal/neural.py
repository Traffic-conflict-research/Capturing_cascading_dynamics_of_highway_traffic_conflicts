# Copyright (c) Facebook, Inc. and its affiliates.

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdiffeq import odeint_adjoint as odeint

import diffeq_layers
from .basic import TemporalPointProcess


class IntensityODEFunc(nn.Module):

    def __init__(self, hdim, dstate_fn, intensity_fn):
        super().__init__()
        self.hdim = hdim
        self.dstate_fn = dstate_fn
        self.intensity_fn = intensity_fn
    def forward(self, t, state):
        Lambda, tpp_state = state
        intensity = self.get_intensity(tpp_state).reshape(-1)
        #print('输出强度',intensity)
        # print('状态导数',self.dstate_fn(t, tpp_state))
        # print('每个时刻输出的强度(内)',intensity)
        return intensity, self.dstate_fn(t, tpp_state)
    def get_intensity(self, tpp_state):
        #print('切片前',tpp_state.shape,tpp_state[..., :self.hdim].shape)
        return torch.sigmoid(self.intensity_fn(tpp_state[..., :self.hdim]) - 2.0) * 50
        
        
# class IntensityODEFunc(nn.Module):

    # def __init__(self, hdim, dstate_fn, intensity_fn, init_lambda2=0.5):
        # super().__init__()
        # self.hdim = hdim
        # self.dstate_fn = dstate_fn
        # self.intensity_fn = intensity_fn
        # # λ2 是时间不变的基础强度参数
        # # 使用 raw parameter，再通过 softplus 保证 λ2 > 0
        # init_lambda2 = torch.tensor(float(init_lambda2))
        # self.lambda2_raw = nn.Parameter(torch.log(torch.expm1(init_lambda2)))

    # def forward(self, t, state):
        # Lambda, tpp_state = state
        # # 计算总强度 λ(t) = λ1(t) + λ2
        # intensity = self.get_intensity(tpp_state).reshape(-1)
        # # 返回 dΛ/dt 和 dh/dt
        # return intensity, self.dstate_fn(t, tpp_state)

    # def get_intensity(self, tpp_state):
        # """
        # λ(t) = λ1(t) + λ2
        # λ1(t): 由隐藏状态 h(t) 决定，因此随时间变化
        # λ2: 可学习的常数项，不随时间变化
        # """
        # # 取隐藏状态 h(t)
        # h = tpp_state[..., :self.hdim]
        # # 动态强度部分 λ1(t)
        # lambda1 = F.softplus(self.intensity_fn(h)).squeeze(-1)
        # # 时间不变的基础强度 λ2
        # lambda2 = F.softplus(self.lambda2_raw)
        # # 总强度
        # intensity = lambda1 + lambda2
        # print('lambda1 + lambda2',lambda1,lambda2)
        # return intensity        
        
        

class GRUHiddenStateODEFunc(nn.Module):

    def __init__(self, dstate_net, update_net):
        super().__init__()
        self.dstate_net = dstate_net
        self.update_net = update_net

    def forward(self, t, tpp_state):
        #print(">>> CONTINUOUS: calling dstate_net")
        #print('输入维度连续演化',tpp_state.shape)##torch.Size([2, 4])
        #print('最终网络输出',self.dstate_net(t, tpp_state))
        return self.dstate_net(t, tpp_state)

    def update_state(self, t, tpp_state, cond=None):
        #print(">>> JUMP: calling GRUCell update_net")
        if cond is None:
            bsz = tpp_state.shape[0]
            cond = torch.zeros(bsz, 0).to(tpp_state)
        #print('输入维度瞬时跳变',tpp_state.shape)##torch.Size([2, 4])

        return self.update_net(cond, tpp_state)


class HiddenStateODEFuncList(nn.Module):

    def __init__(self, *odefuncs):
        super().__init__()
        self.odefuncs = nn.ModuleList(odefuncs)
        
        #print('输入函数',self.odefuncs)

    def forward(self, t, tpp_state):
        #print('输入状态，网络输入的状态，合并',tpp_state)
        states = torch.split(tpp_state, tpp_state.shape[-1] // len(self.odefuncs), dim=-1)
        #print('输入状态，网络输入的状态，分开',states)
        ds = []
        #print('输入网络',len(self.odefuncs),self.odefuncs)
        for s, func in zip(states, self.odefuncs):
            #print('输入状态和网络1',s)
            #print('输入状态和网络2',func)
            ds.append(func(t, s))
        return torch.cat(ds, dim=-1)

    def update_state(self, t, tpp_state, cond=None):
        states = torch.split(tpp_state, tpp_state.shape[-1] // len(self.odefuncs), dim=-1)
        upds = []
        for s, func in zip(states, self.odefuncs):
            # print('输入条件条件33331111',s.shape,cond.shape)
            upds.append(func.update_state(t, s, cond))   
        return torch.cat(upds, dim=-1)


class NeuralPointProcess(TemporalPointProcess):

    dynamics_dict = {
        "gru": GRUHiddenStateODEFunc}

    def __init__(self, cond_dim=0, hidden_dims=[64, 64, 64], cond=False, style="split", actfn="softplus", hdim=None, separate=1, tol=1e-6, otreg_strength=0.1):
        super().__init__()
        if not cond:
            cond_dim = 0
        self.cond = cond
        self.cond_dim = cond_dim
        self.hdim = hidden_dims[0] if hdim is None else hdim
        assert self.hdim % 2 == 0
        self._init_state = nn.Parameter(torch.randn(hidden_dims[0]) / math.sqrt(hidden_dims[0]))

        dynamics = []
        for i in range(separate):
            dstate_net = construct_diffeqnet(hidden_dims[0] // separate, hidden_dims[1:], hidden_dims[0] // separate, time_dependent=False, actfn=actfn, zero_init=True)


            update_net = nn.GRUCell(2, hidden_dims[0] // separate)######这个地方之前是cond_dim，我在其起初上添加PET数值
            
            
            #update_net = GateMLPCell(2, hidden_dims[0] // separate)
            
            dynamics.append(self.dynamics_dict[style](dstate_net, update_net))
            
        #print('动力学输出',len(dynamics),*dynamics)
        

        self.hidden_state_dynamics = HiddenStateODEFuncList(*dynamics)

        intensity_net = nn.Sequential(
            nn.Linear(self.hdim, self.hdim * 4),
            nn.Softplus(),
            nn.Linear(self.hdim * 4, 1))
            
        #print('强度的输入维度',self.hdim)
            
        intensity_odefunc = IntensityODEFunc(self.hdim, self.hidden_state_dynamics, intensity_net)
        self.ode_solver = TimeVariableODE(intensity_odefunc, atol=tol, rtol=tol, energy_regularization=otreg_strength)

    def logprob(self, event_times, spatial_locations, pet,input_mask, t0, t1):
        intensities, Lambda, _ = self.integrate_lambda(event_times, spatial_locations, pet,input_mask, t0, t1)
        #print('强度',intensities)
        log_intensities = torch.log(intensities + 1e-8)
        log_intensities = torch.where(input_mask.bool(), log_intensities, torch.zeros_like(log_intensities))
        logprob = torch.sum(log_intensities, dim=1) - Lambda
        return logprob

    def get_intensity(self, state):
        return self.ode_solver.func.get_intensity(state)

    def integrate_lambda(self, event_times, spatial_location, pet,input_mask, t0, t1, nlinspace=1):
        """
        Args:
            event_times: (N, T)
            spatial_location: (N, T, D)
            input_mask: (N, T)
            t0: (N,) or (1,)
            t1: (N,) or (1,)
        """
        N, T = event_times.shape


        if not self.cond:
            # disable dependence on spatial sample.
            spatial_location = None

        if input_mask is None:
            input_mask = torch.ones_like(event_times)

        input_mask = input_mask.bool()

        init_state = self._init_state[None].expand(N, -1)
        state = (torch.zeros(N).to(init_state),init_state)  # Lambda(t_0)和t_0时刻的隐藏状态  
        #print('初始Lambda,隐藏状态的初始状态',state[0].shape,state[1].shape)##torch.Size([N, 32])
        t0 = t0 if torch.is_tensor(t0) else torch.tensor(t0)
        t0 = t0.expand(N).to(event_times)

        self.ode_solver.nfe = 0
        intensities = []
        prejump_hidden_states = []
        for i in range(T):        
            #print('开始循环',i,T)
            # Set t1 = t0 if the input is masked out at time t1.
            t1_i = torch.where(input_mask[:, i], event_times[:, i], t0)
            #print('每个时刻的状态轨迹的输入',t0,t1_i,state[0].shape,state[1].shape)##torch.Size([2]) torch.Size([2, 4])            
            state_traj = self.ode_solver.integrate(t0, t1_i, state, nlinspace=nlinspace, method="dopri5")
            
            #print('每个时刻的状态轨迹的输出',state_traj[0].shape,state_traj[1].shape)##torch.Size([2, 2]) torch.Size([2, 2, 4])

            hiddens = state_traj[1]  # (1 + nlinspace, N, D)
            if i > 0:
                hiddens = hiddens[1:]
            # set hidden states to zero if input is masked out at the next time step.
            hiddens = torch.where(input_mask[:, i].reshape(1, -1, 1).expand_as(hiddens), hiddens, torch.zeros_like(hiddens))
            #这行代码是在 按 mask 把第 i 个时间步里“无效/ padding 的样本”对应的 hidden 向量清零，有效的保留不变。
            prejump_hidden_states.append(hiddens)
            
            #print('状态轨迹',state_traj[0].shape,state_traj[1].shape)##torch.Size([2, 10]) torch.Size([2, 10, 32])
            state = tuple(s[-1] for s in state_traj)
            #print('状态轨迹处理',len(state),state[0].shape,state[1].shape)##torch.Size([2]) torch.Size([2, 4])
            
            Lambda, tpp_state = state           
            #print('每个时刻输出的强度(外外外外外外外外外外)',self.get_intensity(tpp_state).reshape(-1))与“内”一样           
            intensities.append(self.get_intensity(tpp_state).reshape(-1))
            if i < T - 1 or t1 is not None:
                #print('跳变')
                cond = spatial_location[:, i] if spatial_location is not None else None

                cond_pet = pet[:, i]  # (N,) or (N,1)
                if cond is not None:
                    # 确保 cond_pet 变成 (N,1)
                    cond_pet = cond_pet.unsqueeze(-1) if cond_pet.dim() == 1 else cond_pet
                    # 拼接得到 (N, D+1)
                    cond_all = torch.cat([cond, cond_pet], dim=-1)
                else:
                    cond_all = None                

                #print('cond_all',cond_all.shape)
                #updated_tpp_state = self.hidden_state_dynamics.update_state(event_times[:, i], tpp_state, cond=cond_all)
                updated_tpp_state = self.hidden_state_dynamics.update_state(event_times[:, i], tpp_state, cond=cond)

                #print('后一个时刻updated_tpp_state',updated_tpp_state)
                #print('更新后的隐藏状态1',updated_tpp_state)## torch.Size([2, 4])
                tpp_state = torch.where(input_mask[:, i].reshape(-1, 1).expand_as(tpp_state), updated_tpp_state, tpp_state)
                #print('更新后的隐藏状态2',tpp_state)## torch.Size([2, 4])
                state = (Lambda, tpp_state)
            # Track t0 as the last valid event time.
            t0 = torch.where(input_mask[:, i], event_times[:, i], t0)       
        # print('结束循环')
        if t1 is not None:
            # Integrate from last time sample to t1.
            t1 = t1 if torch.is_tensor(t1) else torch.tensor(t1)
            t1 = t1.expand(N).to(event_times)
            state_traj = self.ode_solver.integrate(t0, t1, state, nlinspace=nlinspace, method="dopri5")
            hiddens = state_traj[1][1:]
            prejump_hidden_states.append(hiddens)
            state = tuple(s[-1] for s in state_traj)
        Lambda, _ = state  # (N,)
        intensities = torch.stack(intensities, dim=1)  # (N, T)
        prejump_hidden_states = torch.cat(prejump_hidden_states, dim=0).transpose(0, 1)  # (N, T * nlinspace, D)
        #print('每个事件点的强度',intensities.shape)##torch.Size([2, 68])
        #print('积分项',Lambda.shape)#torch.Size([2])
        #print('隐藏状态',prejump_hidden_states.shape)##torch.Size([2, 70, 4])
        return intensities, Lambda, prejump_hidden_states


ACTFNS = {
    "softplus": lambda dim: diffeq_layers.diffeq_wrapper(nn.Softplus()),
    "swish": lambda dim: diffeq_layers.diffeq_wrapper(Swish(dim)),
    "celu": lambda dim: diffeq_layers.diffeq_wrapper(nn.CELU()),
    "relu": lambda dim: diffeq_layers.diffeq_wrapper(nn.ReLU(inplace=True))
}


def construct_diffeqnet(input_dim, hidden_dims, output_dim, time_dependent=False, actfn="softplus", zero_init=False, gated=False):

    linear_fn = diffeq_layers.IgnoreLinear if time_dependent else diffeq_layers.ConcatLinear_v2

    if gated:
        linear_fn = GatedLinear

    layers = []
    if len(hidden_dims) > 0:
        dims = [input_dim] + list(hidden_dims)
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            layers.append(linear_fn(d_in, d_out))
            layers.append(ActNorm(d_out))
            if not gated:
                layers.append(ACTFNS[actfn](d_out))
        layers.append(linear_fn(hidden_dims[-1], output_dim))
    else:
        layers.append(linear_fn(input_dim, output_dim))

    # Initialize to zero.
    if zero_init:
        for m in layers[-1].modules():
            if isinstance(m, nn.Linear):
                m.weight.data.fill_(0)
                if m.bias is not None:
                    m.bias.data.fill_(0)
    diffeqnet = diffeq_layers.SequentialDiffEq(*layers)

    return diffeqnet
    



class Sine(nn.Module):

    def forward(self, x):
        return torch.sin(x)


class Swish(nn.Module):

    def __init__(self, dim=1):
        super().__init__()
        self.beta = nn.Parameter(torch.tensor([0.5] * dim))

    def forward(self, x):
        return (x * torch.sigmoid_(x * F.softplus(self.beta)))

    def extra_repr(self):
        return f'{self.beta.nelement()}'


class GatedLinear(nn.Module):

    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.gate = nn.Linear(in_features, out_features)

    def forward(self, x):
        return self.linear(x) * torch.sigmoid(self.gate(x))


class TimeVariableODE(nn.Module):

    start_time = 0.0
    end_time = 1.0

    def __init__(self, func, atol=1e-6, rtol=1e-6, method="dopri5", energy_regularization=0.01):
        super().__init__()
        self.func = func
        self.atol = atol
        self.rtol = rtol
        self.method = method
        self.energy_regularization = energy_regularization
        self.nfe = 0

    def integrate(self, t0, t1, x0, nlinspace=1, method=None):
        #print('积分输入元素',t0, t1, len(x0),x0[0],x0[1])
        ##torch.Size([10]) torch.Size([10]) torch.Size([10]) torch.Size([10, 32])
        assert nlinspace > 0
        method = method or self.method
        
        # print('输入元素第一个',*x0[0])##10，Lammda
        # print('输入元素第二个',*x0[1])##10  32 隐藏状态
        #print('验证在前面验证在前面验证在前面验证在前面',t0, t1, torch.zeros(1).to(x0[0]), *x0)
        solution = odeint(
            self,
            (t0, t1, torch.zeros(1).to(x0[0]), *x0),
            torch.linspace(self.start_time, self.end_time, nlinspace + 1).to(t0),
            rtol=self.rtol,
            atol=self.atol,
            method=method)
            
        _, _, energy, *xs = solution
        #print('输出积分',*xs)
        reg = energy * self.energy_regularization
        #print('积分输出结果（正则前）',WrapRegularization.apply(reg, *xs))
        #print('积分输出结果（正则后）', *xs)
        return WrapRegularization.apply(reg, *xs)

    def forward(self, s, state):
        #print('输入验证',s,state[0],state[1],state[2],state[3],state[4])
        #print('输入的s和state',s.shape, len(state),state[0].shape,state[1].shape,state[2].shape,state[3].shape,state[4].shape)
        #print('输入的s和state数值',s, state[0],state[1],state[2],state[3],state[4])
        ##               torch.Size([]) 5, torch.Size([10]) torch.Size([10]) torch.Size([1]) torch.Size([10]) torch.Size([10, 8])
        """Solves the same dynamics but uses a dummy variable that always integrates [0, 1]."""
        self.nfe += 1
        #print('循环几次',self.nfe)
        t0, t1, _, *x = state
        #print('输入00',*x)#2,2*4

        ratio = (t1 - t0) / (self.end_time - self.start_time)
        t = (s - self.start_time) * ratio + t0

        with torch.enable_grad():
            x = tuple(x_.requires_grad_(True) for x_ in x)
            #print('输入事件时刻',t)
            dx = self.func(t, x)
            #print('导数',t, x)
            #print("max|dh/dt| =", dx[1].abs().max().item())
            dx = tuple(dx_ * ratio.reshape(-1, *([1] * (dx_.ndim - 1))) for dx_ in dx)

            d_energy = sum(torch.sum(dx_ * dx_) for dx_ in dx) / sum(x_.numel() for x_ in x)

        if not self.training:
            dx = tuple(dx_.detach() for dx_ in dx)
        #print('比率',ratio)
        #print('输出输出导数',*dx)#2,2*4
        return tuple([torch.zeros_like(t0), torch.zeros_like(t1), d_energy, *dx])

    def extra_repr(self):
        return f"method={self.method}, atol={self.atol}, rtol={self.rtol}, energy={self.energy_regularization}"


class WrapRegularization(torch.autograd.Function):

    @staticmethod
    def forward(ctx, reg, *x):
        ctx.save_for_backward(reg)
        #print('输出x',len(x),x[0].shape,x[1].shape)##输出x : 2 torch.Size([2, 10]) torch.Size([2, 10, 8]
        return x

    @staticmethod
    def backward(ctx, *grad_x):
        reg, = ctx.saved_variables
        return (torch.ones_like(reg), *grad_x)


def rms_norm(tensor):
    return tensor.pow(2).mean().sqrt()


def max_rms_norm(shapes):
    def _norm(tensor):
        total = 0
        out = []
        for shape in shapes:
            next_total = total + shape.numel()
            out.append(rms_norm(tensor[total:next_total]))
            total = next_total
        assert total == tensor.numel(), "Shapes do not total to the full size of the tensor."
        return max(out)
    return _norm


class ActNorm(nn.Module):

    def __init__(self, num_features, init_scale=1.0):
        super(ActNorm, self).__init__()
        self.num_features = num_features
        self.weight = nn.Parameter(torch.Tensor(num_features))
        self.bias = nn.Parameter(torch.Tensor(num_features))
        self.init_scale = init_scale
        self.register_buffer('initialized', torch.tensor(0))

    def forward(self, x):
        if not self.initialized:
            with torch.no_grad():
                # compute batch statistics
                x_ = x.reshape(-1, x.shape[-1])
                batch_mean = torch.mean(x_, dim=0)
                batch_var = torch.var(x_, dim=0)

                # for numerical issues
                batch_var = torch.max(batch_var, torch.tensor(0.2).to(batch_var))

                self.bias.data.copy_(-batch_mean)
                self.weight.data.copy_(-0.5 * torch.log(batch_var) + math.log(self.init_scale))
                self.initialized.fill_(1)

        bias = self.bias.expand_as(x)
        weight = self.weight.expand_as(x)

        # y = (x + bias) * torch.exp(weight)
        y = (x + bias) * F.softplus(weight)

        return y

    def __repr__(self):
        return ('{name}({num_features})'.format(name=self.__class__.__name__, **self.__dict__))
