# Run Outputs

Large paper-side result files are not tracked in git.

Download the run-output archive from the [release page](https://github.com/NLGithubWP/pTNAS/releases) and extract it from the repository root:

```bash
wget https://github.com/NLGithubWP/pTNAS/releases/download/v1.0/ptnas_run_outputs.tar.gz
tar -xzf ptnas_run_outputs.tar.gz -C run_outputs
```

Expected layout:

```text
run_outputs/
├── code/      # table aggregation and plotting scripts
├── data/      # compact result files used by the paper
├── example_ptnas_10s.csv
└── example_ptnas_10s.log
```

The two example files show the CSV and console log produced by a 10-second pTNAS RelBench run.
