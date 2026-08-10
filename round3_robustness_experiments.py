# %% [markdown]
# # Round-3 Robustness Experiments
# ## Cross-Provider OAuth Capability Topology
#
# This notebook reproduces the graph-based null models and alternative-topology analyses reported in the Round-3 revision. All stochastic baselines use 200 realizations and an initial seed of 42. Reported variability is the sample standard deviation.
#
# Required inputs:
# 1. The observed semantic topology with exactly 1,599 nodes and 6,049 edges.
# 2. The normalized capability table containing `scope_id`, `provider`, `scope`, `resource`, `access_level`, and `sensitivity`; `description` is optional.
#

# %% [markdown]
# ## 1. Install dependencies

# %%
# Install the packages required by the experiments.
# Install before running: pip install python-louvain scikit-learn pandas numpy networkx


# %% [markdown]
# ## 2. Upload and validate the observed graph and capability table

# %%
import io
import pickle
import random
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
from google.colab import files
from community import community_louvain
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("Upload exactly one capability CSV and one graph file.")
print("Supported graph formats: .graphml, .gexf, .gml, .gpickle, .pickle, .pkl")
uploaded = files.upload()

csv_names = [name for name in uploaded if name.lower().endswith(".csv")]
graph_names = [name for name in uploaded if name.lower().endswith(
    (".graphml", ".gexf", ".gml", ".gpickle", ".pickle", ".pkl")
)]

if len(csv_names) != 1:
    raise ValueError(f"Expected exactly one CSV file; received: {csv_names}")
if len(graph_names) != 1:
    raise ValueError(f"Expected exactly one graph file; received: {graph_names}")

csv_name = csv_names[0]
graph_name = graph_names[0]
scope_df = pd.read_csv(io.BytesIO(uploaded[csv_name]))

suffix = Path(graph_name).suffix.lower()
if suffix == ".graphml":
    G = nx.read_graphml(io.BytesIO(uploaded[graph_name]))
elif suffix == ".gexf":
    G = nx.read_gexf(io.BytesIO(uploaded[graph_name]))
elif suffix == ".gml":
    G = nx.parse_gml(uploaded[graph_name].decode("utf-8"))
else:
    G = pickle.loads(uploaded[graph_name])

G = nx.Graph(G)
G.remove_edges_from(nx.selfloop_edges(G))

required_columns = {
    "scope_id", "provider", "scope", "resource", "access_level", "sensitivity"
}
missing_columns = required_columns - set(scope_df.columns)
if missing_columns:
    raise ValueError(
        "The capability CSV is missing required columns: "
        + ", ".join(sorted(missing_columns))
    )

scope_df["scope_id"] = scope_df["scope_id"].astype(str)
G = nx.relabel_nodes(G, {node: str(node) for node in G.nodes()})

attribute_columns = [
    "provider", "scope", "resource", "access_level", "sensitivity"
]
attribute_map = scope_df.set_index("scope_id")[attribute_columns].to_dict("index")
nx.set_node_attributes(G, attribute_map)

if G.number_of_nodes() != 1599 or G.number_of_edges() != 6049:
    raise ValueError(
        f"Unexpected observed topology: {G.number_of_nodes()} nodes and "
        f"{G.number_of_edges()} edges. Expected 1599 nodes and 6049 edges."
    )

graph_nodes = set(G.nodes())
csv_nodes = set(scope_df["scope_id"])
if graph_nodes != csv_nodes:
    raise ValueError(
        "Graph node identifiers and scope_id values do not match exactly. "
        f"Only in graph: {len(graph_nodes - csv_nodes)}; "
        f"only in CSV: {len(csv_nodes - graph_nodes)}."
    )

print("Loaded capability table:", scope_df.shape)
print("Loaded observed graph:", G.number_of_nodes(), "nodes,", G.number_of_edges(), "edges")
print("Optional description column available:", "description" in scope_df.columns)


# %% [markdown]
# ## 3. Fixed settings and helper functions

# %%
from collections import defaultdict

SEED = 42
N_RUNS = 200

random.seed(SEED)
np.random.seed(SEED)

OBS_NODES = G.number_of_nodes()
OBS_EDGES = G.number_of_edges()

print("Observed nodes:", OBS_NODES)
print("Observed edges:", OBS_EDGES)
print("Observed density:", nx.density(G))

def louvain_modularity(graph, seed=42):
    if graph.number_of_edges() == 0:
        return np.nan, {}
    partition = community_louvain.best_partition(graph, random_state=seed)
    q = community_louvain.modularity(partition, graph)
    return q, partition

def cross_provider_edges(graph):
    count = 0
    for u, v in graph.edges():
        pu = graph.nodes[u].get("provider")
        pv = graph.nodes[v].get("provider")
        if pu is not None and pv is not None and pu != pv:
            count += 1
    return count


# %% [markdown]
# ## 4. Run all robustness experiments
#
# The provider-label null topology preserves provider counts, reconstructs the attribute-based topology using exact normalized-resource agreement for cross-provider connectivity, and density-matches the result to 6,049 edges.

# %%
# ============================================================
# 1. OBSERVED TOPOLOGY
# ============================================================

Q_obs, part_obs = louvain_modularity(G, SEED)

print("\nOBSERVED")
print("Modularity:", Q_obs)
print("Communities:", len(set(part_obs.values())))
print("Bridges:", cross_provider_edges(G))
print("Clustering:", nx.average_clustering(G))


# ============================================================
# 2. ER RANDOM GRAPH
# Preserves number of nodes and edges
# ============================================================

random_q = []

nodes = list(G.nodes())

for i in range(N_RUNS):

    H = nx.gnm_random_graph(
        n=OBS_NODES,
        m=OBS_EDGES,
        seed=SEED + i
    )

    mapping = {
        idx: nodes[idx]
        for idx in range(len(nodes))
    }

    H = nx.relabel_nodes(H, mapping)

    q, _ = louvain_modularity(H, SEED + i)
    random_q.append(q)

print("\nRANDOM GRAPH")
print("Mean modularity:", np.mean(random_q))
print("SD:", np.std(random_q, ddof=1))


# ============================================================
# 3. CONFIGURATION MODEL
# Degree sequence preserved in expectation
# ============================================================

degrees = [d for _, d in G.degree()]

config_q = []

for i in range(N_RUNS):

    M = nx.configuration_model(
        degrees,
        seed=SEED + i
    )

    # Convert multigraph to simple undirected graph
    H = nx.Graph(M)
    H.remove_edges_from(nx.selfloop_edges(H))

    mapping = {
        idx: nodes[idx]
        for idx in range(len(nodes))
    }

    H = nx.relabel_nodes(H, mapping)

    q, _ = louvain_modularity(H, SEED + i)
    config_q.append(q)

print("\nCONFIGURATION MODEL")
print("Mean modularity:", np.mean(config_q))
print("SD:", np.std(config_q, ddof=1))


# ============================================================
# 4. EXACT DEGREE-PRESERVING RANDOMIZATION
# Double-edge swaps preserve each node's degree exactly
# ============================================================

degree_q = []

for i in range(N_RUNS):

    H = G.copy()

    nx.double_edge_swap(
        H,
        nswap=10 * H.number_of_edges(),
        max_tries=100 * H.number_of_edges(),
        seed=SEED + i
    )

    q, _ = louvain_modularity(H, SEED + i)
    degree_q.append(q)

print("\nEXACT DEGREE-PRESERVING")
print("Mean modularity:", np.mean(degree_q))
print("SD:", np.std(degree_q, ddof=1))


# ============================================================
# 5. DENSITY-MATCHED PROVIDER-LABEL PERMUTATION
#
# Preserves:
# - topology node count
# - provider-size distribution
# - final edge count = observed edge count
#
# Provider labels are permuted, then an alternative null topology
# is reconstructed using the same attribute-based rules.
# For cross-provider connectivity, this null model uses exact
# normalized-resource agreement, corresponding to the restrictive
# formulation of Rule 3. The resulting graph is then density-matched
# to the observed number of edges.
# ============================================================

def build_semantic_graph(df):
    """
    Construct the provider-label-permuted null topology using the
    attribute-based graph rules. Cross-provider edges use exact
    normalized-resource agreement, corresponding to the restrictive
    formulation of Rule 3. This function is used only for the
    provider-label permutation baseline.
    """

    H = nx.Graph()

    for _, row in df.iterrows():

        sid = row["scope_id"]

        H.add_node(
            sid,
            provider=row["provider"],
            scope=row["scope"],
            resource=row["resource"],
            access_level=row["access_level"],
            sensitivity=row["sensitivity"]
        )

    # ---------- Rule 1 ----------
    # Same provider + resource

    for _, grp in df.groupby(["provider", "resource"]):

        ids = grp["scope_id"].tolist()

        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                H.add_edge(
                    ids[i],
                    ids[j],
                    rule="R1"
                )

    # ---------- Rule 2 ----------
    # Same provider + sensitivity + access level

    for _, grp in df.groupby(
        ["provider", "sensitivity", "access_level"]
    ):

        ids = grp["scope_id"].tolist()

        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                H.add_edge(
                    ids[i],
                    ids[j],
                    rule="R2"
                )

    # ---------- Rule 3 ----------
    # Cross-provider exact normalized-resource agreement
    # Restrictive formulation of Rule 3 used for this null model

    resource_groups = df.groupby("resource")

    for resource, grp in resource_groups:

        providers = grp["provider"].nunique()

        if providers < 2:
            continue

        rows = grp[
            ["scope_id", "provider"]
        ].to_records(index=False)

        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):

                if rows[i].provider != rows[j].provider:

                    H.add_edge(
                        rows[i].scope_id,
                        rows[j].scope_id,
                        rule="R3"
                    )

    # ---------- Rule 4 ----------
    # Identity-related capabilities within provider ecosystem

    identity_df = df[
        df["sensitivity"].astype(str).str.lower().eq("identity")
    ]

    for _, grp in identity_df.groupby("provider"):

        ids = grp["scope_id"].tolist()

        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                H.add_edge(
                    ids[i],
                    ids[j],
                    rule="R4"
                )

    return H


def density_match_graph(H, target_edges, seed=42):

    rng = np.random.default_rng(seed)

    edges = list(H.edges())

    if len(edges) <= target_edges:
        return H.copy()

    chosen_idx = rng.choice(
        len(edges),
        size=target_edges,
        replace=False
    )

    chosen_edges = [
        edges[i]
        for i in chosen_idx
    ]

    M = nx.Graph()

    M.add_nodes_from(
        H.nodes(data=True)
    )

    M.add_edges_from(chosen_edges)

    return M


provider_labels = scope_df["provider"].values.copy()

perm_q = []
perm_bridges = []
perm_clustering = []
perm_edges = []

for run in range(N_RUNS):

    shuffled_df = scope_df.copy()

    rng = np.random.default_rng(
        SEED + run
    )

    shuffled_df["provider"] = rng.permutation(
        provider_labels
    )

    H = build_semantic_graph(
        shuffled_df
    )

    H = density_match_graph(
        H,
        OBS_EDGES,
        SEED + run
    )

    q, _ = louvain_modularity(
        H,
        SEED + run
    )

    perm_q.append(q)

    perm_bridges.append(
        cross_provider_edges(H)
    )

    perm_clustering.append(
        nx.average_clustering(H)
    )

    perm_edges.append(
        H.number_of_edges()
    )


print("\nDENSITY-MATCHED PROVIDER LABEL PERMUTATION")

print(
    "Edges:",
    np.mean(perm_edges)
)

print(
    "Modularity:",
    np.mean(perm_q),
    "+/-",
    np.std(perm_q, ddof=1)
)

print(
    "Mean clustering:",
    np.mean(perm_clustering)
)

print(
    "Mean bridges:",
    np.mean(perm_bridges)
)

greater_equal = np.sum(
    np.array(perm_q) >= Q_obs
)

empirical_p = (
    greater_equal + 1
) / (
    N_RUNS + 1
)

print(
    "Permutations >= observed:",
    greater_equal
)

print(
    "Empirical p:",
    empirical_p
)


# ============================================================
# 6. TF-IDF TEXT-SIMILARITY TOPOLOGY
# Density matched to 6049 edges
# ============================================================

text_df = scope_df.copy()

# Use capability text.
# Prefer description where available;
# fall back to scope name.

if "description" in text_df.columns:

    text_df["text"] = (
        text_df["scope"].fillna("").astype(str)
        + " "
        + text_df["description"].fillna("").astype(str)
    )

else:

    text_df["text"] = (
        text_df["scope"].fillna("").astype(str)
    )


vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2)
)

X = vectorizer.fit_transform(
    text_df["text"]
)

similarity = cosine_similarity(
    X,
    dense_output=False
)


candidate_edges = []

coo = similarity.tocoo()

for i, j, score in zip(
    coo.row,
    coo.col,
    coo.data
):

    if i >= j:
        continue

    if score <= 0:
        continue

    candidate_edges.append(
        (
            float(score),
            text_df.iloc[i]["scope_id"],
            text_df.iloc[j]["scope_id"]
        )
    )


candidate_edges.sort(
    key=lambda x: x[0],
    reverse=True
)

top_edges = candidate_edges[
    :OBS_EDGES
]


G_text = nx.Graph()

for _, row in text_df.iterrows():

    G_text.add_node(
        row["scope_id"],
        provider=row["provider"],
        scope=row["scope"]
    )


for score, u, v in top_edges:

    G_text.add_edge(
        u,
        v,
        similarity=score
    )


Q_text, part_text = louvain_modularity(
    G_text,
    SEED
)


print("\nTF-IDF TEXT-SIMILARITY GRAPH")
print("Nodes:", G_text.number_of_nodes())
print("Edges:", G_text.number_of_edges())
print("Modularity:", Q_text)
print(
    "Cross-provider edges:",
    cross_provider_edges(G_text)
)


# ============================================================
# 7. MICROSOFT-EXCLUSION SENSITIVITY
# ============================================================

non_ms_nodes = [
    n
    for n, d in G.nodes(data=True)
    if d.get("provider") != "Microsoft"
]

G_no_ms = G.subgraph(
    non_ms_nodes
).copy()

Q_no_ms, part_no_ms = louvain_modularity(
    G_no_ms,
    SEED
)

print("\nWITHOUT MICROSOFT")
print("Nodes:", G_no_ms.number_of_nodes())
print("Edges:", G_no_ms.number_of_edges())
print(
    "Communities:",
    len(set(part_no_ms.values()))
)
print("Modularity:", Q_no_ms)
print(
    "Cross-provider bridges:",
    cross_provider_edges(G_no_ms)
)


# ============================================================
# 8. SAVE RESULTS
# ============================================================

results = pd.DataFrame({
    "experiment": [
        "Observed topology",
        "Random graph",
        "Configuration model",
        "Exact degree-preserving randomization",
        "Density-matched provider-label permutation",
        "Text-similarity topology"
    ],

    "modularity_mean": [
        Q_obs,
        np.mean(random_q),
        np.mean(config_q),
        np.mean(degree_q),
        np.mean(perm_q),
        Q_text
    ],

    "modularity_sd": [
        np.nan,
        np.std(random_q, ddof=1),
        np.std(config_q, ddof=1),
        np.std(degree_q, ddof=1),
        np.std(perm_q, ddof=1),
        np.nan
    ]
})

display(results)

results.to_csv(
    "/content/oauth_round3_robustness_results.csv",
    index=False
)

# %% [markdown]
# ## 5. Download generated results

# %%
from google.colab import files

output_files = [
    "/content/oauth_round3_robustness_results.csv"
]

for output_file in output_files:
    if Path(output_file).exists():
        files.download(output_file)


