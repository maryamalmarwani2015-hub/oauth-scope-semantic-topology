# Cross-Provider OAuth Capability Topology

This repository contains the datasets, source code, network outputs, supplementary materials, and robustness-analysis artifacts used in the paper:

**Cross-Provider OAuth Capability Topology: A Structural Network Analysis of Modern Authorization Ecosystems**

## Contents

### Core Dataset and Topology

- `unified_oauth_scope_dictionary.csv` — normalized OAuth capability dictionary
- `semantic_topology_edges.csv` — semantic relationships between capabilities
- `oauth_scope_semantic_topology.graphml` — complete semantic topology
- `global_network_metrics.csv` — global network metrics
- `scope_centrality_metrics.csv` — capability-level centrality measures
- `community_summary.csv` — detected community summaries
- `cross_provider_bridges.csv` — cross-provider bridge relationships
- `build_topology.py` — original topology-construction code

### Round 3 Robustness Experiments

- `round3_robustness_experiments.py` — Python code implementing the graph-based null models, alternative topologies, and Rule 3 sensitivity analyses
- `oauth_round3_robustness_results.csv` — summary of the generated robustness results

The robustness experiments include:

1. Random graphs preserving the observed node and edge counts
2. Configuration-model networks
3. Exact degree-preserving randomization
4. Provider-label permutation analysis
5. TF–IDF text-similarity topology
6. Strict Rule 3 sensitivity analysis

All stochastic analyses use 200 realizations and an initial random seed of 42. Reported variability represents the sample standard deviation.

## Dataset Summary

- 1,599 OAuth capabilities
- 6,049 semantic relationships
- 525 detected communities
- 2,307 cross-provider bridge relationships
- Observed modularity: 0.9045

## Main Robustness Results

| Topology | Modularity |
|---|---:|
| Observed topology | 0.9045 |
| Random graph | 0.3873 ± 0.0022 |
| Configuration model | 0.3091 ± 0.0020 |
| Exact degree-preserving randomization | 0.3015 ± 0.0022 |
| Provider-label null topology | 0.8881 ± 0.0064 |
| TF–IDF text-similarity topology | 0.8753 |

Under the strict Rule 3 formulation, the number of cross-provider bridges decreased from 2,307 to 894, while modularity remained high at 0.9341.

## Reproducibility

The topology is generated from publicly documented OAuth capability definitions using deterministic semantic mapping rules.

To reproduce the Round 3 experiments, run `round3_robustness_experiments.py` in Google Colab and upload:

- `unified_oauth_scope_dictionary.csv`
- `oauth_scope_semantic_topology.graphml`

The script validates the input topology and generates the robustness-analysis results.
