"""Names of the MLP search space and of the zero-cost proxies."""


class Config:
    # Search space of NAS-Bench-Tabular
    MLPSP = "mlp_sp"

    # Proxy names, also the keys in the score files
    PTPROXY = "pTProxy"
    GRAD_NORM = "grad_norm"
    NAS_WOT = "nas_wot"
    SYNFLOW = "synflow"
    PRUNE_FISHER = "fisher"
    PRUNE_GRASP = "grasp"
    PRUNE_SNIP = "snip"
    NTK_COND_NUM = "ntk_cond_num"
    NTK_TRACE = "ntk_trace"
    NTK_TRACE_APPROX = "ntk_trace_approx"
    WEIGHT_NORM = "weight_norm"
