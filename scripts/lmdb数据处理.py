from fairchem.core.datasets import LmdbDataset


ds = LmdbDataset({"src": "data/100k/train"})
print(f"训练集总样本数量: {len(ds)}")

sample = ds[10]
print(sample, f"样本类型: {type(sample)}")
for k, v in sample.items():
    print(f"{k}: {v.shape if hasattr(v, 'shape') else v}")