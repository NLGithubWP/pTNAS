# Datasets

The data comes in two archives:

- `nas_bench_tabular.tar.gz` (0.3 GB, from [NAS-Bench-Tabular](https://github.com/NLGithubWP/NAS-Bench-Tabular)): the training results and baseline proxy scores of the MLP search space.
- `ptnas_datasets.tar.gz` (0.5 GB, [release page](https://github.com/NLGithubWP/pTNAS/releases)): the pTProxy scores, the ResDNN and BlockMixed spaces, and the RelBench datasets.

Download and extract them from the repository root:

```bash
wget https://github.com/NLGithubWP/NAS-Bench-Tabular/releases/download/v1.0/nas_bench_tabular.tar.gz
wget https://github.com/NLGithubWP/pTNAS/releases/download/v1.0/ptnas_datasets.tar.gz
tar -xzf nas_bench_tabular.tar.gz -C datasets
tar -xzf ptnas_datasets.tar.gz
```

Expected layout:

```text
datasets/
├── nas_bench_tabular/
│   ├── trained/             # training results of the MLP space (NAS-Bench-Tabular)
│   ├── scores/              # proxy scores of the MLP space (NAS-Bench-Tabular); pTProxy scores: *_ptproxy.npz
│   ├── space_resdnn/
│   └── space_blockmixed/
└── fit-medium-table/        # RelBench datasets
```
