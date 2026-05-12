#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.font_manager import FontProperties
from torch.utils.data import DataLoader
import pickle
# =========================
# 添加项目路径
# =========================
sys.path.append("/home/wangtao/下载/NSTPP")

import datasets
from models import SelfAttentiveCNFSpatiotemporalModel
from viz_dataset import load_data

torch.backends.cudnn.benchmark = True


# =========================
# 基本配置
# =========================
TIME_RANGE = 30
DATA_LOCATION = "highway_diverging"


def cast(tensor, device):
    return tensor.float().to(device)


def prepare_all_batches(test_loader, device):
    """
    一次性缓存所有 batch，避免反复遍历 DataLoader
    """
    all_batches = []
    for batch in test_loader:
        event_times, spatial_locations, pet, input_mask = map(
            lambda x: cast(x, device), batch
        )
        all_batches.append((event_times, spatial_locations, pet, input_mask))
    return all_batches


def compute_intensity_from_batch(model, batch_data, seq_index=0, t0=0.0, t1=TIME_RANGE):
    """
    计算事件发生时刻的强度
    返回：intensity, et, sl, p
    """
    event_times, spatial_locations, pet, input_mask = batch_data
    et = event_times[seq_index].unsqueeze(0)       # (1, T)
    sl = spatial_locations[seq_index].unsqueeze(0) # (1, T, 2)
    p = pet[seq_index].unsqueeze(0)                # (1, T)
    ms = input_mask[seq_index].unsqueeze(0)        # (1, T)
    valid_idx = torch.nonzero(ms > 0.5, as_tuple=False).squeeze(-1)
    assert valid_idx.numel() > 0, "这条序列没有真实事件"
    intensity = model.get_intensity_event(et, sl, p, ms, t0, t1)
    return intensity, et, sl, p


def prepare_sequence_cache(batch_data, seq_index=0):
    """
    提取固定不变的数据，供不同 t_query 重复使用
    """
    event_times, spatial_locations, pet, input_mask = batch_data
    et = event_times[seq_index]       # (T,)
    sl = spatial_locations[seq_index] # (T, 2)
    p = pet[seq_index]                # (T,)
    ms = input_mask[seq_index]        # (T,)

    valid_idx = torch.nonzero(ms > 0.5, as_tuple=False).squeeze(-1)
    assert valid_idx.numel() > 0, "这条序列没有真实事件"

    return {
        "et": et,
        "sl": sl,
        "p": p,
        "valid_idx": valid_idx,
    }

def compute_intensity_at_time_from_cache(model, cache, t_query, t0_value=0.0, t1_value=TIME_RANGE):
    """
    计算给定时刻 t_query 的强度
    """
    et = cache["et"]
    sl = cache["sl"]
    p = cache["p"]
    valid_idx = cache["valid_idx"]
    t_query_t = torch.as_tensor(t_query, device=et.device, dtype=et.dtype).view(1)
    hist_valid = valid_idx[et[valid_idx] < t_query_t.item()]
    if hist_valid.numel() == 0:
        et_hist = et.new_zeros((0,))
        sl_hist = sl.new_zeros((0, sl.shape[-1]))
        p_hist = p.new_zeros((0,))
    else:
        et_hist = et[hist_valid]
        sl_hist = sl[hist_valid]
        p_hist = p[hist_valid]

    intensity = model.get_intensity_event_con(
        t_query_t, et_hist, sl_hist, p_hist, t0=t0_value, t1=t1_value
    )
    return intensity


def collect_intensity_all_all_fast(model, test_loader, test_set, device, time_range, t_grid):
    """
    高效版本：
    - test_loader 只遍历一次
    - 每个 batch 只预处理一次
    - 每个 batch 的固定部分只缓存一次
    """
    model.eval()
    all_batches = prepare_all_batches(test_loader, device)
    intensity_all_all = []

    with torch.no_grad():
        for batch_index_values in range(len(test_set)):##len(test_set)
            batch_data = all_batches[batch_index_values]
            # _intensity_event, _time_event, _location, _pet = compute_intensity_from_batch(
                # model=model,
                # batch_data=batch_data,
                # seq_index=0,
                # t0=0.0,
                # t1=time_range,
            # )
            cache = prepare_sequence_cache(batch_data, seq_index=0)

            lam_list = []
            for moment in t_grid:
                lam = compute_intensity_at_time_from_cache(
                    model=model,
                    cache=cache,
                    t_query=float(moment),
                    t0_value=0.0,
                    t1_value=time_range,
                )
                lam_list.append(lam[:, -1][0])

            intensity_all = torch.stack(lam_list).detach().cpu().numpy().tolist()
            intensity_all_all.append(intensity_all)

    return np.asarray(intensity_all_all, dtype=float), all_batches


def build_model(device):
    model = SelfAttentiveCNFSpatiotemporalModel(
        dim=2,
        hidden_dims=[64, 64, 64],
        tpp_hidden_dims=[32, 32],
        actfn="swish",
        tpp_cond=True,
        tpp_style="gru",
        tpp_actfn="softplus",
        share_hidden=True,
        solve_reverse=False,
        l2_attn=True,
        tol=1e-4,
        otreg_strength=1e-4,
        tpp_otreg_strength=1e-4,
        layer_type="concat",
        lowvar_trace=True,
    ).to(device)
    return model





def parse_args():
    parser = argparse.ArgumentParser(description="计算并保存强度 intensity_all_all")
    parser.add_argument(
        "--name_data",
        type=str,
        default="ACT_3s",
        help="数据名称，例如 ACT_3s")
    parser.add_argument(
        "--data_path",
        type=str,
        default="/home/wangtao/下载/NSTPP/Data/Highway_A_3.npz",
        help="输入 npz 数据路径")
    parser.add_argument(
        "--time_range",
        type=float,
        default=30,
        help="时间范围，默认 30")
    parser.add_argument(
        "--dt",
        type=float,
        default=0.03,
        help="时间步长，默认 0.01")
    return parser.parse_args()


def main():
    args = parse_args()

    name_data = args.name_data
    path_act = args.data_path
    time_range = args.time_range
    dt = args.dt


    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    print("name_data:", name_data)
    print("data_path:", path_act)

    # =========================
    # 加载模型
    # =========================
    model = build_model(device)

    save_dir = f"/home/wangtao/下载/NSTPP/experiments/highway_diverging/weight/{name_data}/model"
    ckpt_path = os.path.join(save_dir, "000000450_model.pth")

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"模型文件不存在: {ckpt_path}")

    checkpt = torch.load(ckpt_path, map_location="cpu")
    sd = checkpt["state_dict"]

    if len(sd) > 0:
        k0 = next(iter(sd.keys()))
        if k0.startswith("module."):
            sd = {k.replace("module.", "", 1): v for k, v in sd.items()}

    target = model.module if hasattr(model, "module") else model
    missing, unexpected = target.load_state_dict(sd, strict=False)

    print("Loaded checkpoint.")
    print("Missing keys (first 20):", missing[:20])
    print("Unexpected keys (first 20):", unexpected[:20])

    # =========================
    # 加载数据
    # =========================
    test_set = load_data(DATA_LOCATION, split="train", data_path=path_act)
    test_loader = DataLoader(
        test_set,
        batch_size=1,
        shuffle=False,
        collate_fn=datasets.spatiotemporal_events_collate_fn,
    )

    n_seq = len(test_set)
    print("序列数 (len(test_set)) =", n_seq)

    avg_T = sum(int(test_set[i].shape[0]) for i in range(len(test_set))) / len(test_set)
    print("平均第1维长度 =", avg_T)

    # =========================
    # 计算强度
    # =========================
    t_grid = np.arange(0.0, time_range + 1e-9, dt)



    def to_cpu_numpy(obj):
        if torch.is_tensor(obj):
            return obj.detach().cpu().numpy()
        elif isinstance(obj, list):
            return [to_cpu_numpy(x) for x in obj]
        elif isinstance(obj, tuple):
            return tuple(to_cpu_numpy(x) for x in obj)
        elif isinstance(obj, dict):
            return {k: to_cpu_numpy(v) for k, v in obj.items()}
        else:
            return obj


    intensity_all_all, _all_batches = collect_intensity_all_all_fast(
        model=model,
        test_loader=test_loader,
        test_set=test_set,
        device=device,
        time_range=time_range,
        t_grid=t_grid,
    )

    # 转 CPU / numpy
    intensity_all_all = to_cpu_numpy(intensity_all_all)
    _all_batches = to_cpu_numpy(_all_batches)

    # 1. 保存主结果
    save_path = f"/home/wangtao/下载/NSTPP/experiments/highway_diverging/intensity/intensity_{name_data}.npy"
    np.save(save_path, intensity_all_all)

    # 2. 保存复杂结构
    batch_path = f"/home/wangtao/下载/NSTPP/experiments/highway_diverging/intensity/all_batches_{name_data}.pkl"
    with open(batch_path, "wb") as f:
        pickle.dump(_all_batches, f)

    print("已保存到:", save_path)
    print("batch已保存到:", batch_path)
    print("输出 shape:", np.shape(intensity_all_all))


if __name__ == "__main__":
    main()