# Copyright (c) Facebook, Inc. and its affiliates.

import re
import numpy as np
import torch


############将数据进行标准化
class SpatioTemporalDataset_(torch.utils.data.Dataset):
    def __init__(self, train_set, test_set, train):
        self.S_mean, self.S_std = self._standardize(train_set)

        S_mean_ = torch.cat([torch.zeros(1, 1).to(self.S_mean), self.S_mean], dim=1)
        S_std_ = torch.cat([torch.ones(1, 1).to(self.S_std), self.S_std], dim=1)
        self.dataset = [(torch.tensor(seq) - S_mean_) / S_std_ for seq in (train_set if train else test_set)]
    def __len__(self):
        return len(self.dataset)
    def _standardize(self, dataset):
        dataset = [torch.tensor(seq) for seq in dataset]
        full = torch.cat(dataset, dim=0)
        S = full[:, 1:]
        S_mean = S.mean(0, keepdims=True)
        S_std = S.std(0, keepdims=True)
        return S_mean, S_std
    def unstandardize(self, spatial_locations):
        return spatial_locations * self.S_std + self.S_mean
    def ordered_indices(self):
        lengths = np.array([seq.shape[0] for seq in self.dataset])
        indices = np.argsort(lengths)
        return indices, lengths[indices]
    def batch_by_size(self, max_events):
        try:
            from data_utils_fast import batch_by_size_fast
        except ImportError:
            raise ImportError('Please run `python setup.py build_ext --inplace`')
        indices, num_tokens = self.ordered_indices()
        if not isinstance(indices, np.ndarray):
            indices = np.fromiter(indices, dtype=np.int64, count=-1)
        num_tokens_fn = lambda i: num_tokens[i]
        return batch_by_size_fast(
            indices, num_tokens_fn, max_tokens=max_events, max_sentences=-1, bsz_mult=1)

    def __getitem__(self, index):
        return self.dataset[index]
        
        
        
class SpatioTemporalDataset(torch.utils.data.Dataset):

    def __init__(self, train_set, test_set, train, pet_in_last_col=True):
        """
        train_set/test_set: list of numpy arrays, each (T, 3) or (T, 4)
            - (T,3): [t,x,y]
            - (T,4): [t,x,y,pet]  (pet 在最后一列)
        train: bool
        pet_in_last_col: True 表示最后一列是 PET 且不做标准化
        """
        # 取一个样本判断维度

        sample_dim = train_set[0].shape[1]
        self.dim = sample_dim

        # ✅ 要标准化的列：只标准化 x,y（第 1 和 2 列）
        # 如果你未来还有更多空间维度，可以自行扩展
        self.std_cols = [1, 2]
        # ✅ 只用 train_set 计算 x,y 的 mean/std
        self.S_mean, self.S_std = self._standardize_xy(train_set)
        # --- 构造整条特征维度的 mean/std（让不想标准化的列 mean=0,std=1）
        # shape: (1, dim)
        S_mean_full = torch.zeros(1, self.dim, dtype=self.S_mean.dtype)
        S_std_full  = torch.ones(1, self.dim, dtype=self.S_std.dtype)

        # 把 x,y 的 mean/std 填进去
        S_mean_full[:, self.std_cols] = self.S_mean
        S_std_full[:, self.std_cols]  = self.S_std
        # ✅ PET 列保持不变：mean=0,std=1（默认就是这样）
        # 如果 pet_in_last_col=True，则 PET 在最后一列，不需要填任何东西
        base_set = train_set if train else test_set
        self.dataset = [(torch.tensor(seq, dtype=S_mean_full.dtype) - S_mean_full) / S_std_full for seq in base_set]

    def __len__(self):
        return len(self.dataset)

    def _standardize_xy(self, dataset):
        """只对 x,y 计算 mean/std（不包含 t，也不包含 PET）"""
        dataset = [torch.tensor(seq) for seq in dataset]
        full = torch.cat(dataset, dim=0)   # (T_total, dim)

        xy = full[:, self.std_cols]        # 只取 x,y 两列
        xy_mean = xy.mean(0, keepdims=True)  # (1,2)
        xy_std  = xy.std(0, keepdims=True)   # (1,2)

        # 避免 std = 0 造成除零
        xy_std = torch.clamp(xy_std, min=1e-8)

        return xy_mean, xy_std

    def unstandardize_xy(self, spatial_locations_xy):
        """把标准化后的 (x,y) 还原回原始尺度"""
        return spatial_locations_xy * self.S_std + self.S_mean

    def ordered_indices(self):
        lengths = np.array([seq.shape[0] for seq in self.dataset])
        indices = np.argsort(lengths)
        return indices, lengths[indices]

    def batch_by_size(self, max_events):
        try:
            from data_utils_fast import batch_by_size_fast
        except ImportError:
            raise ImportError('Please run `python setup.py build_ext --inplace`')

        indices, num_tokens = self.ordered_indices()

        if not isinstance(indices, np.ndarray):
            indices = np.fromiter(indices, dtype=np.int64, count=-1)
        num_tokens_fn = lambda i: num_tokens[i]

        return batch_by_size_fast(
            indices, num_tokens_fn, max_tokens=max_events, max_sentences=-1, bsz_mult=1,
        )

    def __getitem__(self, index):
        return self.dataset[index]        
        
        
        


class Earthquakes(SpatioTemporalDataset):

    def __init__(self, split="train"):
        assert split in ["train", "val", "test"]
        self.split = split
        dataset = np.load("data/earthquakes/earthquakes_jp.npz")
        exclude_from_train = (dataset.files[::30] + dataset.files[1::30] + dataset.files[2::30] + dataset.files[3::30]
                              + dataset.files[4::30] + dataset.files[5::30] + dataset.files[6::30] + dataset.files[7::30]
                              + dataset.files[8::30] + dataset.files[9::30] + dataset.files[10::30])
        val_files = dataset.files[3::30]
        test_files = dataset.files[7::30]
        #train_files = set(dataset.files).difference(exclude_from_train)
        
        train_files = sorted(set(dataset.files).difference(exclude_from_train))
        train_files = train_files[: len(train_files)//4]

        
                
        file_splits = {"train": train_files, "val": val_files, "test": test_files}
        train_set = [dataset[f] for f in train_files]       
        split_set = [dataset[f] for f in file_splits[split]]
        super().__init__(train_set, split_set, split == "train")###对应父类

    def extra_repr(self):
        return f"Split: {self.split}"
        
        
class MyWindows(SpatioTemporalDataset):
    """
    npz: key -> (N,3) array, columns [t, x, y]
    key format: t{table_id}_m{start_minute}, e.g. t3_m000120
    """
    def __init__(self, split="train", npz_path="/home/wangtao/下载/NSTPP/Data/Tianjin_data_3.npz",#df1_like_earthquake_N0_200
                 val_ratio=0.1, test_ratio=0.1, seed=0):
        assert split in ["train", "val", "test"]
        self.split = split
        dataset = np.load(npz_path)
        

        # 解析每个 key 的 table_id
        pat = re.compile(r"^t(\d+)_m(\d+)$")
        key_table = {}
        for k in dataset.files:
            m = pat.match(k)
            if m is None:
                raise ValueError(f"Key format not match: {k}")
            table_id = int(m.group(1))
            key_table[k] = table_id


        # table_id 列表
        table_ids = sorted(set(key_table.values()))
        

        # 打乱并切分 table_id
        rng = np.random.default_rng(seed)
        perm = rng.permutation(table_ids)

        n = len(perm)
        
        n_test = max(1, int(round(n * test_ratio)))
        n_val  = max(1, int(round(n * val_ratio)))

        test_tables = set(perm[:n_test])
        val_tables  = set(perm[n_test:n_test+n_val])
        train_tables= set(perm[n_test+n_val:])
        
        

        # 生成 key 列表
        train_files = sorted([k for k in dataset.files if key_table[k] in train_tables])
        val_files   = sorted([k for k in dataset.files if key_table[k] in val_tables])
        test_files  = sorted([k for k in dataset.files if key_table[k] in test_tables])

        file_splits = {"train": train_files, "val": val_files, "test": test_files}

        train_set = [dataset[f] for f in train_files]
        split_set = [dataset[f] for f in file_splits[split]]
        
        
        # print("数据窗口[MyWindows] split =", split)
        # print("[MyWindows] train_set len =", len(train_set))
        # print("[MyWindows] split_set len =", len(split_set))
        super().__init__(train_set, split_set, split == "train")
        


    def extra_repr(self):
        return f"Split: {self.split}"


# def spatiotemporal_events_collate_fn(data):
    # """Input is a list of tensors with shape (T, 1 + D)
        # where T may be different for each tensor.

    # Returns:
        # event_times: (N, max_T)
        # spatial_locations: (N, max_T, D)
        # mask: (N, max_T)
    # """
    # if len(data) == 0:
        # # Dummy batch, sometimes this occurs when using multi-GPU.
        # return torch.zeros(1, 1), torch.zeros(1, 1, 2), torch.zeros(1, 1)
    # dim = data[0].shape[1]
    # lengths = [seq.shape[0] for seq in data]
    # max_len = max(lengths)
    # padded_seqs = [torch.cat([s, torch.zeros(max_len - s.shape[0], dim).to(s)], 0) if s.shape[0] != max_len else s for s in data]
    # data = torch.stack(padded_seqs, dim=0)
    # event_times = data[:, :, 0]
    # spatial_locations = data[:, :, 1:]
    # mask = torch.stack([torch.cat([torch.ones(seq_len), torch.zeros(max_len - seq_len)], dim=0) for seq_len in lengths])
    # return event_times, spatial_locations, mask

class MyWindows_Highway_merging(SpatioTemporalDataset):
    """
    npz: key -> (N,3) array, columns [t, x, y]
    key format: t{table_id}_m{start_minute}, e.g. t3_m000120
    """
    def __init__(self, split="train", npz_path="/home/wangtao/下载/NSTPP/Data/Highway_A_1.5.npz",#df1_like_earthquake_N0_200
                 val_ratio=0.1, test_ratio=0.1, seed=0):
        assert split in ["train", "val", "test"]
        self.split = split
        dataset = np.load(npz_path)
        

        # 解析每个 key 的 table_id
        pat = re.compile(r"^t(\d+)_m(\d+)$")
        key_table = {}
        for k in dataset.files:
            m = pat.match(k)
            if m is None:
                raise ValueError(f"Key format not match: {k}")
            table_id = int(m.group(1))
            key_table[k] = table_id


        # table_id 列表
        table_ids = sorted(set(key_table.values()))
        

        # 打乱并切分 table_id
        rng = np.random.default_rng(seed)
        perm = rng.permutation(table_ids)

        n = len(perm)
        
        n_test = max(1, int(round(n * test_ratio)))
        n_val  = max(1, int(round(n * val_ratio)))

        test_tables = set(perm[:n_test])
        val_tables  = set(perm[n_test:n_test+n_val])
        train_tables= set(perm[n_test+n_val:])
        
        

        # 生成 key 列表
        train_files = sorted([k for k in dataset.files if key_table[k] in train_tables])
        val_files   = sorted([k for k in dataset.files if key_table[k] in val_tables])
        test_files  = sorted([k for k in dataset.files if key_table[k] in test_tables])
        
        # print('test_files',test_files)
        # print('val_files',val_files)
        # print('train_files',train_files)

        file_splits = {"train": train_files, "val": val_files, "test": test_files}

        train_set = [dataset[f] for f in train_files]
        split_set = [dataset[f] for f in file_splits[split]]
        
        #print('train_set',train_set[0])
        
        
        # print("数据窗口[MyWindows] split =", split)
        # print("[MyWindows] train_set len =", len(train_set))
        # print("[MyWindows] split_set len =", len(split_set))
        super().__init__(train_set, split_set, split == "train")
        


    def extra_repr(self):
        return f"Split: {self.split}"
class MyWindows_Highway_diverging(SpatioTemporalDataset):
    """
    npz: key -> (N,3) array, columns [t, x, y]
    key format: t{table_id}_m{start_minute}, e.g. t3_m000120
    """
    def __init__(self, split="train", npz_path="/home/wangtao/下载/NSTPP/Data/Highway_A_1.5.npz",#df1_like_earthquake_N0_200
                 val_ratio=0.1, test_ratio=0.1, seed=0):
        assert split in ["train", "val", "test"]
        self.split = split
        dataset = np.load(npz_path)
        

        # 解析每个 key 的 table_id
        pat = re.compile(r"^t(\d+)_m(\d+)$")
        key_table = {}
        for k in dataset.files:
            m = pat.match(k)
            if m is None:
                raise ValueError(f"Key format not match: {k}")
            table_id = int(m.group(1))
            key_table[k] = table_id


        # table_id 列表
        table_ids = sorted(set(key_table.values()))
        

        # 打乱并切分 table_id
        rng = np.random.default_rng(seed)
        perm = rng.permutation(table_ids)

        n = len(perm)
        
        n_test = max(1, int(round(n * test_ratio)))
        n_val  = max(1, int(round(n * val_ratio)))

        test_tables = set(perm[:n_test])
        val_tables  = set(perm[n_test:n_test+n_val])
        train_tables= set(perm[n_test+n_val:])
        
        

        # 生成 key 列表
        train_files = sorted([k for k in dataset.files if key_table[k] in train_tables])
        val_files   = sorted([k for k in dataset.files if key_table[k] in val_tables])
        test_files  = sorted([k for k in dataset.files if key_table[k] in test_tables])
        
        # print('test_files',test_files)
        # print('val_files',val_files)
        # print('train_files',train_files)

        file_splits = {"train": train_files, "val": val_files, "test": test_files}

        train_set = [dataset[f] for f in train_files]
        split_set = [dataset[f] for f in file_splits[split]]
        
        #print('train_set',train_set[0])
        
        
        # print("数据窗口[MyWindows] split =", split)
        # print("[MyWindows] train_set len =", len(train_set))
        # print("[MyWindows] split_set len =", len(split_set))
        super().__init__(train_set, split_set, split == "train")
        


    def extra_repr(self):
        return f"Split: {self.split}"

# def spatiotemporal_events_collate_fn(data):
    # """Input is a list of tensors with shape (T, 1 + D)
        # where T may be different for each tensor.

    # Returns:
        # event_times: (N, max_T)
        # spatial_locations: (N, max_T, D)
        # mask: (N, max_T)
    # """
    # if len(data) == 0:
        # # Dummy batch, sometimes this occurs when using multi-GPU.
        # return torch.zeros(1, 1), torch.zeros(1, 1, 2), torch.zeros(1, 1)
    # dim = data[0].shape[1]
    # lengths = [seq.shape[0] for seq in data]
    # max_len = max(lengths)
    # padded_seqs = [torch.cat([s, torch.zeros(max_len - s.shape[0], dim).to(s)], 0) if s.shape[0] != max_len else s for s in data]
    # data = torch.stack(padded_seqs, dim=0)
    # event_times = data[:, :, 0]
    # spatial_locations = data[:, :, 1:]
    # mask = torch.stack([torch.cat([torch.ones(seq_len), torch.zeros(max_len - seq_len)], dim=0) for seq_len in lengths])
    # return event_times, spatial_locations, mask

def spatiotemporal_events_collate_fn(data):

    """
    Input: list of tensors with shape (T, 1 + D + 1)
           e.g. (T, 4) = [t, x, y, pet]

    Returns:
        event_times:       (N, max_T)
        spatial_locations: (N, max_T, D)
        pet_values:        (N, max_T)
        mask:              (N, max_T)
    """

    if len(data) == 0:
        # Dummy batch, sometimes this occurs when using multi-GPU.
        return (
            torch.zeros(1, 1),
            torch.zeros(1, 1, 2),
            torch.zeros(1, 1),
            torch.zeros(1, 1),
        )

    dim = data[0].shape[1]  # = 1 + D + 1
    lengths = [seq.shape[0] for seq in data]
    max_len = max(lengths)

    # --- padding 到 max_len ---
    padded_seqs = [
        torch.cat(
            [s, torch.zeros(max_len - s.shape[0], dim).to(s)], dim=0
        ) if s.shape[0] != max_len else s
        for s in data
    ]

    data = torch.stack(padded_seqs, dim=0)  # (N, max_T, dim)


    # --- 拆分 ---
    event_times = data[:, :, 0]         # (N, max_T)

    # spatial: 取 1~(倒数第二列)，最后一列是 PET
    spatial_locations = data[:, :, 1:-1]  # (N, max_T, D)

    # PET: 取最后一列
    pet_values = data[:, :, -1]         # (N, max_T)

    # --- mask ---
    mask = torch.stack([
        torch.cat([torch.ones(seq_len), torch.zeros(max_len - seq_len)], dim=0)
        for seq_len in lengths
    ])  # (N, max_T)
    

    return event_times, spatial_locations, pet_values, mask
