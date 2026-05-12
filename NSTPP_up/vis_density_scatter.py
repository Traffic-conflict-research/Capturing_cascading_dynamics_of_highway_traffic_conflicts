import os
import gc
from itertools import islice

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")  # 不在前端渲染，省内存
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.font_manager import FontProperties

import datasets
from models import SelfAttentiveCNFSpatiotemporalModel
from viz_dataset import load_data

# -------------------------
# 基本配置
# -------------------------
torch.backends.cudnn.benchmark = True
mpl.rcParams['axes.unicode_minus'] = False
plt.rcParams["axes.unicode_minus"] = False

fp_en = FontProperties(fname="/home/wangtao/.local/share/fonts/TIMES.TTF", size=14)
fp_cn = FontProperties(fname="/home/wangtao/.local/share/fonts/SIMSUN.TTC", size=14)

plt.rcParams.update({
    'font.family': ['AR PL UMing CN'],
    'font.size': 12,
    'axes.titlesize': 12,
    'axes.labelsize': 12,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'mathtext.fontset': 'cm',
    'mathtext.rm': 'serif',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.spines.bottom': True,
    'axes.spines.left': True,
    'xtick.minor.visible': False,
    'ytick.minor.visible': False,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
    'xtick.top': False,
    'ytick.right': False,
    'axes.grid': False
})

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def cast(x, device):
    return x.float().to(device)

# -------------------------
# 模型 + checkpoint
# -------------------------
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
    lowvar_trace=True
).to(device)

SAVE_DIR = "/home/wangtao/下载/NSTPP/experiments/intersection/atten_change_kernel"
ckpt_path = os.path.join(SAVE_DIR, "000001550_model_my_attention.pth")

checkpt = torch.load(ckpt_path, map_location="cpu")
sd = checkpt["state_dict"]

# 兼容 module. 前缀
if len(sd) > 0:
    k0 = next(iter(sd.keys()))
    if k0.startswith("module."):
        sd = {k.replace("module.", "", 1): v for k, v in sd.items()}

target = model.module if hasattr(model, "module") else model
missing, unexpected = target.load_state_dict(sd, strict=False)
print("Loaded checkpoint.")
print("Missing keys (first 20):", missing[:20])
print("Unexpected keys (first 20):", unexpected[:20])

# -------------------------
# 数据
# -------------------------
test_set = load_data("intersection", split="train")
test_loader = torch.utils.data.DataLoader(
    test_set,
    batch_size=1,
    shuffle=False,
    collate_fn=datasets.spatiotemporal_events_collate_fn
)
print("序列数 =", len(test_set))

# -------------------------
# 可视化配置
# -------------------------
BBOXES = {
    "intersection": (6.000766978537968, 84.99784193817753,
                     22.10028986375719, 69.13462429014783)
}

base_dir = "/home/wangtao/下载/NSTPP/experiments/intersection/atten_change_kernel"
img_path = "/home/wangtao/下载/NSTPP/Tianjin.png"
os.makedirs(base_dir, exist_ok=True)

# 背景图只读一次
img_bg = plt.imread(img_path)

# 推理模式
model.eval()
torch.set_grad_enabled(False)

def compute_density_at_time(
    model, test_loader, dataset, dataset_name="intersection",
    device=None, batch_index=0, seq_index=0,
    t_query=None, k=None, grid_N=80, fp64=False, t0_value=0.0, t1_value=3
):
    assert dataset_name in BBOXES, f"Unknown dataset_name: {dataset_name}"
    assert hasattr(dataset, "S_mean") and hasattr(dataset, "S_std"), "dataset 必须有 S_mean / S_std"
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    batch = next(islice(test_loader, batch_index, None))
    event_times, spatial_locations, pet, input_mask = map(lambda x: cast(x, device), batch)

    et = event_times[seq_index]       # (T,)
    sl = spatial_locations[seq_index] # (T,2)
    p  = pet[seq_index]
    ms = input_mask[seq_index]        # (T,)

    valid_idx = torch.nonzero(ms > 0.5, as_tuple=False).squeeze(-1)
    assert valid_idx.numel() > 0, "这条序列没有真实事件"

    if t_query is None:
        assert k is not None, "t_query 和 k 至少提供一个"
        assert k < valid_idx.numel(), f"k={k} 超出真实事件数量 {valid_idx.numel()}"
        t_query = et[valid_idx[k]].item()

    t_query_t = torch.as_tensor(t_query, device=device, dtype=et.dtype).view(1)

    hist_valid = valid_idx[et[valid_idx] < t_query_t.item()]
    if hist_valid.numel() == 0:
        et_hist = et.new_zeros((0,))
        sl_hist = sl.new_zeros((0, sl.shape[-1]))
        p_hist  = p.new_zeros((0,))
    else:
        et_hist = et[hist_valid]
        sl_hist = sl[hist_valid]
        p_hist  = p[hist_valid]

    # 网格（原始坐标）
    x_min, x_max, y_min, y_max = BBOXES[dataset_name]
    xs = np.linspace(x_min, x_max, grid_N)
    ys = np.linspace(y_min, y_max, grid_N)
    X, Y = np.meshgrid(xs, ys)
    S_orig = np.stack([X.reshape(-1), Y.reshape(-1)], axis=1)

    # 标准化
    S = torch.tensor(S_orig, device=device)
    S = S.double() if fp64 else S.float()
    S_mean = dataset.S_mean
    S_std  = dataset.S_std
    S_mean_t = torch.tensor(S_mean, device=device, dtype=S.dtype) if not torch.is_tensor(S_mean) else S_mean.to(device=device, dtype=S.dtype)
    S_std_t  = torch.tensor(S_std,  device=device, dtype=S.dtype) if not torch.is_tensor(S_std)  else S_std.to(device=device, dtype=S.dtype)
    S_norm = (S - S_mean_t) / S_std_t

    t0 = torch.as_tensor(t0_value, device=device, dtype=et.dtype).view(1)
    t1 = None if t1_value is None else torch.as_tensor(t1_value, device=device, dtype=et.dtype).view(1)

    logp_fn = model.spatial_conditional_logprob_fn(t_query_t, et_hist, sl_hist, p_hist, t0, t1)

    with torch.no_grad():
        chunk = 256
        outs = []
        M = S_norm.shape[0]
        for i in range(0, M, chunk):
            outs.append(logp_fn(S_norm[i:i + chunk]))
        logp = torch.cat(outs, dim=0)

    logp = logp - logp.max()
    Z = logp.exp().cpu().numpy().reshape(grid_N, grid_N)

    dx = (x_max - x_min) / (grid_N - 1)
    dy = (y_max - y_min) / (grid_N - 1)
    Z = Z / (Z.sum() * dx * dy + 1e-12)

    sl_orig = (sl * S_std_t) + S_mean_t
    position = (sl[valid_idx[k]] * S_std_t) + S_mean_t  # 最新点（对应 k）

    return X, Y, Z, t_query_t, sl_orig.detach().cpu().numpy(), hist_valid, (x_min, x_max, y_min, y_max), position


# -------------------------
# 主循环：保存图像
# -------------------------
for batch_ in range(0, 100):
    print("batch =", batch_)
    batch_dir = os.path.join(base_dir, f"batch_{batch_:03d}")
    os.makedirs(batch_dir, exist_ok=True)

    T = int(test_set[batch_].shape[0])

    for k in range(0, T):
        fig = ax = cs = cbar = size_ax = None
        X = Y = Z = t_query_t = sl_orig_np = hist_valid = bbox = position_new = None
        X_px = Y_px = hist_raw_np = pts = px = py = sizes = None

        try:
            with torch.no_grad():
                X, Y, Z, t_query_t, sl_orig_np, hist_valid, bbox, position_new = compute_density_at_time(
                    model=model,
                    test_loader=test_loader,
                    dataset=test_set,
                    dataset_name="intersection",
                    device=device,
                    batch_index=batch_,
                    seq_index=0,
                    k=k,
                    grid_N=80
                )

            if X is None:
                continue

            if isinstance(Z, np.ndarray) and Z.dtype == np.float64:
                Z = Z.astype(np.float32, copy=False)

            fig, ax = plt.subplots(figsize=(6, 5))
            ax.imshow(img_bg, extent=[0, 3840, 0, 2160], alpha=0.7, zorder=1)

            x_min, x_max, y_min, y_max = bbox
            X_px = (X - x_min) / (x_max - x_min) * 3840.0
            Y_px = (Y - y_min) / (y_max - y_min) * 2160.0

            cs = ax.contour(X_px, Y_px, Z, levels=30, cmap="jet", alpha=0.5, zorder=2)

            cbar = fig.colorbar(cs, ax=ax, fraction=0.026, pad=0.04)
            cbar.set_label("冲突风险", fontproperties=fp_cn)
            for tick in cbar.ax.get_yticklabels():
                tick.set_fontproperties(fp_en)

            if hist_valid is not None and hist_valid.numel() > 0:
                hist_raw_np = np.sort(hist_valid.detach().cpu().numpy())
                pts = sl_orig_np[hist_raw_np]
                px = (pts[:, 0] - x_min) / (x_max - x_min) * 3840.0
                py = (pts[:, 1] - y_min) / (y_max - y_min) * 2160.0

                px_new = (position_new[0].detach().cpu().numpy()[0] - x_min) / (x_max - x_min) * 3840.0
                py_new = (position_new[0].detach().cpu().numpy()[1] - y_min) / (y_max - y_min) * 2160.0

                n = len(hist_raw_np)
                s_min, s_max = 30, 260
                gamma = 2.0
                r = np.array([1.0], dtype=float) if n == 1 else (np.linspace(0, 1, n) ** gamma)
                sizes = s_min + (s_max - s_min) * r

                ax.scatter(px, py, s=sizes, marker="x", c="black", linewidths=2, zorder=3)
                ax.scatter([px_new], [py_new], s=220, marker="x", c="red",
                           edgecolors="red", linewidths=2, zorder=4)

                size_ax = fig.add_axes([0.05, 0.737, 0.80, 0.07])
                size_ax.set_xlim(0, 1)
                size_ax.set_ylim(0, 1)
                size_ax.axis("off")
                xs_bar = np.linspace(0.10, 0.90, 8)
                ys_bar = np.ones(8) * 0.45
                sizes_bar = np.linspace(s_min, s_max, 8)
                size_ax.scatter(xs_bar, ys_bar, s=sizes_bar, marker="x", c="k", linewidths=2, zorder=10)
                size_ax.text(0.5, 1.3, "事件邻近程度（越大越邻近）",
                             ha="center", va="top", fontproperties=fp_cn)

            ax.set_xlim(0, 3840)
            ax.set_ylim(0, 2160)

            for lab in ax.get_xticklabels():
                lab.set_fontproperties(fp_en)
            for lab in ax.get_yticklabels():
                lab.set_fontproperties(fp_en)

            legend_handle_x = Line2D([0], [0], marker="x", linestyle="None",
                                     markeredgecolor="k", color="k",
                                     markersize=10, markeredgewidth=2)
            legend_handle_tri = Line2D([0], [0], marker="x", linestyle="None",
                                       markeredgecolor="r", markerfacecolor="r",
                                       color="red", markersize=10, markeredgewidth=2)
            ax.legend([legend_handle_x, legend_handle_tri],
                      ["历史冲突事件", "最新冲突事件"],
                      loc="upper right", frameon=True, prop=fp_cn)

            t_val = float(t_query_t.item())
            out_path = os.path.join(batch_dir, f"batch_{batch_}_k_{k:04d}_t_{t_val:.3f}.png")
            fig.savefig(out_path, dpi=300, bbox_inches="tight")

        finally:
            if cs is not None:
                for col in cs.collections:
                    try:
                        col.remove()
                    except Exception:
                        pass
            if fig is not None:
                plt.close(fig)

            del fig, ax, cs, cbar, size_ax
            del X, Y, Z, t_query_t, sl_orig_np, hist_valid, bbox, position_new
            del X_px, Y_px, hist_raw_np, pts, px, py, sizes
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()

    print(f"saved batch {batch_} -> {batch_dir}")

