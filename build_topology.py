#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OAuth Scope Semantic Topology Builder

Author:
Maryam Almarwani

Description
-----------
Builds a unified OAuth capability dictionary and constructs a conservative
semantic authorization topology across multiple OAuth providers.

The script collects documented OAuth capabilities from public provider sources,
normalizes them into a common representation, builds a semantic topology,
computes network metrics, detects communities, and exports all results.

Outputs
-------
- google_scopes.csv
- microsoft_scopes.csv
- github_scopes.csv
- slack_scopes.csv
- additional_provider_scopes.csv
- unified_oauth_scope_dictionary.csv
- semantic_topology_edges.csv
- global_network_metrics.csv
- scope_centrality_metrics.csv
- centrality_with_communities.csv
- community_summary.csv
- cross_provider_bridges.csv
- oauth_scope_semantic_topology.graphml
- summary.json
- figures/*.png

License
-------
MIT License
"""

from __future__ import annotations

import json
import itertools
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import requests
from community import community_louvain
from tqdm import tqdm


OUTPUT_DIR = Path("oauthscopebuilder_v4_results")
FIGURES_DIR = OUTPUT_DIR / "figures"

HEADERS = {
    "User-Agent": "Mozilla/5.0 OAuthScopeBuilder Research Script"
}


# ---------------------------------------------------------------------
# Basic utilities
# ---------------------------------------------------------------------

def safe_get(url: str, timeout: int = 30) -> str:
    """Return webpage text if the request succeeds, otherwise return an empty string."""
    try:
        response = requests.get(url, headers=HEADERS, timeout=timeout)
        print(f"{url} -> {response.status_code}")
        if response.status_code == 200:
            return response.text
    except Exception as exc:
        print(f"Request failed: {url} | {exc}")
    return ""


def normalize_text(value: object) -> str:
    """Normalize a scope string."""
    return str(value).strip().replace("\\/", "/")


def infer_access_level(scope: str) -> str:
    """Infer a coarse access level from the scope name."""
    text = str(scope).lower()

    if any(token in text for token in ["admin", "manage", "delete", "write", "readwrite", "modify", "full", "all"]):
        if any(token in text for token in ["readwrite", "write", "modify", "admin", "manage", "delete", "full"]):
            return "write_or_admin"

    if any(token in text for token in ["readonly", "read.only", "read", "view"]):
        return "read"

    if any(token in text for token in ["email", "profile", "openid", "identity", "signin", "user"]):
        return "identity"

    return "other"


def infer_resource(scope: str) -> str:
    """Infer a resource label from a provider-specific scope name."""
    text = str(scope)
    low = text.lower()

    if "googleapis.com/auth/" in low:
        tail = low.split("/auth/")[-1]
        tail = tail.replace(".readonly", "").replace(".read", "").replace(".write", "")
        return tail.split(".")[0].split("/")[0]

    if "." in text and ":" not in text and "/" not in text:
        return text.split(".")[0].lower()

    if ":" in text:
        return text.split(":")[0].lower()

    return low.split(".")[0].split(":")[0].replace("-", "_")


def infer_service(scope: str, provider: str) -> str:
    """Infer a service label from a scope and provider."""
    resource = infer_resource(scope)

    if provider == "GitHub":
        if "repo" in scope:
            return "repository"
        if "org" in scope:
            return "organization"
        if "user" in scope:
            return "user"
        if "package" in scope:
            return "packages"

    return resource


def infer_sensitivity(scope: str) -> str:
    """Infer a coarse sensitivity category from the scope name."""
    text = str(scope).lower()

    if any(token in text for token in ["mail", "gmail", "email", "message", "chat"]):
        return "communication"

    if any(token in text for token in ["drive", "files", "file", "storage", "repo", "repository"]):
        return "content"

    if any(token in text for token in ["calendar", "event"]):
        return "calendar"

    if any(token in text for token in ["directory", "group", "org", "organization", "team", "member"]):
        return "organization"

    if any(token in text for token in ["user", "profile", "openid", "identity", "signin"]):
        return "identity"

    if any(token in text for token in ["admin", "manage", "policy", "audit", "security"]):
        return "administration"

    if any(token in text for token in ["payment", "billing", "finance", "wallet"]):
        return "financial"

    return "general"


def make_record(provider: str, scope: str, source_url: str, description: str = "") -> Dict[str, str]:
    """Create a normalized capability record."""
    scope = normalize_text(scope)

    return {
        "provider": provider,
        "scope": scope,
        "service": infer_service(scope, provider),
        "resource": infer_resource(scope),
        "access_level": infer_access_level(scope),
        "sensitivity": infer_sensitivity(scope),
        "description": description,
        "source_url": source_url,
        "scope_id": f"{provider}::{scope}",
    }


# ---------------------------------------------------------------------
# Scope collection
# ---------------------------------------------------------------------

def collect_google_scopes(limit_apis: Optional[int] = None) -> pd.DataFrame:
    """Collect OAuth scopes from Google API Discovery documents."""
    records: List[Dict[str, str]] = []
    index_url = "https://www.googleapis.com/discovery/v1/apis"

    text = safe_get(index_url)
    if not text:
        return pd.DataFrame()

    data = json.loads(text)
    items = data.get("items", [])
    if limit_apis is not None:
        items = items[:limit_apis]

    seen = set()

    for item in tqdm(items, desc="Google APIs"):
        discovery_url = item.get("discoveryRestUrl")
        api_name = item.get("name", "")

        if not discovery_url:
            continue

        doc_text = safe_get(discovery_url, timeout=20)
        if not doc_text:
            continue

        try:
            doc = json.loads(doc_text)
        except Exception:
            continue

        scopes = doc.get("auth", {}).get("oauth2", {}).get("scopes", {})

        for scope, meta in scopes.items():
            if scope in seen:
                continue

            seen.add(scope)
            description = meta.get("description", "") if isinstance(meta, dict) else ""

            record = make_record("Google", scope, discovery_url, description)
            record["api_name"] = api_name
            records.append(record)

        time.sleep(0.05)

    df = pd.DataFrame(records)
    print(f"Collected {len(df)} Google scopes.")
    return df


def collect_microsoft_scopes() -> pd.DataFrame:
    """Collect Microsoft Graph permissions from the public permissions reference."""
    url = "https://learn.microsoft.com/en-us/graph/permissions-reference"
    html = safe_get(url)

    if not html:
        return pd.DataFrame()

    candidates = sorted(
        set(re.findall(r"\b[A-Z][A-Za-z0-9]+(?:\.[A-Z][A-Za-z0-9]+){1,4}\b", html))
    )

    bad_prefixes = {"HTTP", "HTML", "JSON", "URI", "URL", "SDK", "API"}
    records = []

    for candidate in candidates:
        if candidate.split(".")[0] in bad_prefixes:
            continue
        if len(candidate) < 5:
            continue

        records.append(make_record("Microsoft", candidate, url))

    df = pd.DataFrame(records).drop_duplicates(subset=["scope"])
    print(f"Collected {len(df)} Microsoft scopes.")
    return df


def collect_github_scopes() -> pd.DataFrame:
    """Create a curated GitHub OAuth scope dictionary."""
    source = "https://docs.github.com/en/apps/oauth-apps/building-oauth-apps/scopes-for-oauth-apps"

    scopes = [
        "repo", "repo:status", "repo_deployment", "public_repo", "repo:invite",
        "security_events", "workflow",
        "write:packages", "read:packages", "delete:packages",
        "admin:org", "write:org", "read:org", "manage_runners:org",
        "admin:public_key", "write:public_key", "read:public_key",
        "admin:repo_hook", "write:repo_hook", "read:repo_hook",
        "admin:org_hook",
        "gist", "notifications",
        "user", "read:user", "user:email", "user:follow",
        "delete_repo",
        "write:discussion", "read:discussion",
        "admin:enterprise", "manage_billing:enterprise",
        "read:enterprise", "scim:enterprise", "audit_log",
        "codespace", "copilot",
    ]

    df = pd.DataFrame([make_record("GitHub", scope, source) for scope in scopes])
    print(f"Collected {len(df)} GitHub scopes.")
    return df


def collect_slack_scopes() -> pd.DataFrame:
    """Create a Slack OAuth scope dictionary and enrich it from public documentation when possible."""
    source = "https://docs.slack.dev/reference/scopes"

    curated_scopes = [
        "app_mentions:read", "channels:history", "channels:join", "channels:manage",
        "channels:read", "chat:write", "chat:write.public", "chat:write.customize",
        "commands", "conversations.connect:manage", "conversations.connect:read",
        "files:read", "files:write", "groups:history", "groups:read", "groups:write",
        "im:history", "im:read", "im:write", "incoming-webhook",
        "links:read", "links:write", "mpim:history", "mpim:read", "mpim:write",
        "pins:read", "pins:write", "reactions:read", "reactions:write",
        "reminders:read", "reminders:write", "remote_files:read", "remote_files:share",
        "remote_files:write", "team:read", "users.profile:read",
        "users.profile:write", "users:read", "users:read.email", "users:write",
        "workflow.steps:execute", "bookmarks:read", "bookmarks:write",
        "canvases:read", "canvases:write", "datastore:read", "datastore:write",
    ]

    html = safe_get(source)
    extra_scopes: List[str] = []

    if html:
        extra_scopes = re.findall(r"\b[a-z][a-z0-9_]*:[a-z0-9_.:-]+\b", html)

    scopes = sorted(set(curated_scopes + extra_scopes))
    df = pd.DataFrame([make_record("Slack", scope, source) for scope in scopes])

    print(f"Collected {len(df)} Slack scopes.")
    return df


def collect_additional_provider_scopes() -> pd.DataFrame:
    """Create small curated dictionaries for Discord, Dropbox, and Notion."""
    records: List[Dict[str, str]] = []

    discord_source = "https://discord.com/developers/docs/topics/oauth2"
    discord_scopes = [
        "identify", "email", "connections", "guilds", "guilds.join", "guilds.members.read",
        "gdm.join", "rpc", "rpc.notifications.read", "rpc.voice.read", "rpc.voice.write",
        "rpc.activities.write", "bot", "webhook.incoming", "messages.read",
        "applications.builds.upload", "applications.builds.read",
        "applications.commands", "applications.commands.update",
        "applications.commands.permissions.update", "applications.store.update",
        "applications.entitlements", "activities.read", "activities.write",
        "relationships.read", "voice", "dm_channels.read", "role_connections.write",
    ]

    for scope in discord_scopes:
        records.append(make_record("Discord", scope, discord_source))

    dropbox_source = "https://developers.dropbox.com/oauth-guide"
    dropbox_scopes = [
        "account_info.read", "files.metadata.read", "files.metadata.write",
        "files.content.read", "files.content.write", "sharing.read", "sharing.write",
        "file_requests.read", "file_requests.write", "contacts.read", "team_info.read",
        "team_data.member", "team_data.content.read", "team_data.content.write",
        "team_data.governance.read", "team_data.governance.write",
        "members.read", "members.write", "groups.read", "groups.write",
        "sessions.list", "sessions.modify", "events.read",
    ]

    for scope in dropbox_scopes:
        records.append(make_record("Dropbox", scope, dropbox_source))

    notion_source = "https://developers.notion.com/docs/authorization"
    notion_scopes = [
        "read_content", "update_content", "insert_content",
        "read_user", "read_comment", "create_comment",
        "read_database", "update_database",
    ]

    for scope in notion_scopes:
        records.append(make_record("Notion", scope, notion_source))

    df = pd.DataFrame(records)
    print(f"Collected {len(df)} additional provider scopes.")
    return df


# ---------------------------------------------------------------------
# Dataset construction
# ---------------------------------------------------------------------

def build_unified_scope_dictionary(output_dir: Path) -> pd.DataFrame:
    """Build and export the unified OAuth capability dictionary."""
    google_df = collect_google_scopes()
    microsoft_df = collect_microsoft_scopes()
    github_df = collect_github_scopes()
    slack_df = collect_slack_scopes()
    additional_df = collect_additional_provider_scopes()

    google_df.to_csv(output_dir / "google_scopes.csv", index=False)
    microsoft_df.to_csv(output_dir / "microsoft_scopes.csv", index=False)
    github_df.to_csv(output_dir / "github_scopes.csv", index=False)
    slack_df.to_csv(output_dir / "slack_scopes.csv", index=False)
    additional_df.to_csv(output_dir / "additional_provider_scopes.csv", index=False)

    scope_df = pd.concat(
        [google_df, microsoft_df, github_df, slack_df, additional_df],
        ignore_index=True,
    )

    scope_df = scope_df.drop_duplicates(subset=["provider", "scope"]).reset_index(drop=True)
    scope_df["scope_id"] = scope_df["provider"] + "::" + scope_df["scope"]

    scope_df.to_csv(output_dir / "unified_oauth_scope_dictionary.csv", index=False)
    scope_df.to_excel(output_dir / "unified_oauth_scope_dictionary.xlsx", index=False)

    print("\nUnified scope dictionary")
    print("------------------------")
    print(f"Total scopes: {len(scope_df)}")
    print("\nProvider distribution:")
    print(scope_df["provider"].value_counts().to_string())
    print("\nAccess-level distribution:")
    print(scope_df["access_level"].value_counts().to_string())
    print("\nSensitivity distribution:")
    print(scope_df["sensitivity"].value_counts().to_string())

    return scope_df


# ---------------------------------------------------------------------
# Topology construction
# ---------------------------------------------------------------------

def add_edge(
    graph: nx.Graph,
    edge_records: List[Dict[str, object]],
    source: str,
    target: str,
    edge_type: str,
    weight: int,
) -> None:
    """Add a weighted semantic edge to the graph and record it."""
    if source == target:
        return

    if graph.has_edge(source, target):
        graph[source][target]["weight"] += weight
        graph[source][target]["edge_types"] += ";" + edge_type
    else:
        graph.add_edge(source, target, weight=weight, edge_types=edge_type)

    edge_records.append(
        {
            "source": source,
            "target": target,
            "edge_type": edge_type,
            "weight": weight,
        }
    )


def build_semantic_topology(scope_df: pd.DataFrame, output_dir: Path) -> Tuple[nx.Graph, pd.DataFrame]:
    """Build and export the conservative semantic topology."""
    graph = nx.Graph()

    for _, row in scope_df.iterrows():
        graph.add_node(
            row["scope_id"],
            provider=row["provider"],
            scope=row["scope"],
            service=row["service"],
            resource=row["resource"],
            access_level=row["access_level"],
            sensitivity=row["sensitivity"],
        )

    edge_records: List[Dict[str, object]] = []

    # Rule 1: same provider and same resource.
    for (_, _), group in scope_df.groupby(["provider", "resource"]):
        ids = group["scope_id"].tolist()

        if 1 < len(ids) <= 25:
            for source, target in itertools.combinations(ids, 2):
                add_edge(graph, edge_records, source, target, "same_provider_same_resource", 3)

    # Rule 2: same provider, sensitivity, and access level.
    for (_, _, _), group in scope_df.groupby(["provider", "sensitivity", "access_level"]):
        ids = group["scope_id"].tolist()

        if 2 <= len(ids) <= 15:
            for source, target in itertools.combinations(ids, 2):
                add_edge(graph, edge_records, source, target, "same_provider_same_sensitivity_access", 1)

    # Rule 3: cross-provider resource bridge.
    for sensitivity, group in scope_df.groupby("sensitivity"):
        if sensitivity == "general":
            continue

        rows = group.to_dict("records")

        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                left = rows[i]
                right = rows[j]

                if left["provider"] == right["provider"]:
                    continue

                left_resource = str(left["resource"]).lower()
                right_resource = str(right["resource"]).lower()

                if (
                    left_resource == right_resource
                    or left_resource in right_resource
                    or right_resource in left_resource
                ):
                    add_edge(
                        graph,
                        edge_records,
                        left["scope_id"],
                        right["scope_id"],
                        "cross_provider_resource_bridge",
                        2,
                    )

    # Rule 4: identity cluster within provider.
    for provider, group in scope_df.groupby("provider"):
        identity_ids = group[group["sensitivity"] == "identity"]["scope_id"].tolist()

        if 1 < len(identity_ids) <= 30:
            for source, target in itertools.combinations(identity_ids, 2):
                add_edge(graph, edge_records, source, target, "provider_identity_cluster", 2)

    edge_df = pd.DataFrame(edge_records).drop_duplicates()

    edge_df.to_csv(output_dir / "semantic_topology_edges.csv", index=False)
    nx.write_graphml(graph, output_dir / "oauth_scope_semantic_topology.graphml")

    print("\nSemantic topology")
    print("-----------------")
    print(f"Nodes: {graph.number_of_nodes()}")
    print(f"Edges: {graph.number_of_edges()}")
    print(f"Density: {nx.density(graph):.6f}")
    print(f"Connected components: {nx.number_connected_components(graph)}")

    print("\nEdge type distribution:")
    if len(edge_df):
        print(edge_df["edge_type"].value_counts().to_string())
    else:
        print("No edges created.")

    return graph, edge_df


# ---------------------------------------------------------------------
# Network analysis
# ---------------------------------------------------------------------

def compute_global_metrics(graph: nx.Graph, output_dir: Path) -> pd.DataFrame:
    """Compute and export global network metrics."""
    components = sorted(nx.connected_components(graph), key=len, reverse=True)
    largest_component_size = len(components[0]) if components else 0

    metrics = {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "density": nx.density(graph),
        "connected_components": nx.number_connected_components(graph),
        "largest_component_size": largest_component_size,
        "largest_component_ratio": largest_component_size / max(graph.number_of_nodes(), 1),
        "average_clustering": nx.average_clustering(graph) if graph.number_of_nodes() > 0 else 0,
    }

    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(output_dir / "global_network_metrics.csv", index=False)

    print("\nGlobal network metrics")
    print("----------------------")
    print(metrics_df.to_string(index=False))

    return metrics_df


def compute_centrality(graph: nx.Graph, output_dir: Path) -> pd.DataFrame:
    """Compute and export centrality metrics."""
    degree = dict(graph.degree())
    weighted_degree = dict(graph.degree(weight="weight"))

    if graph.number_of_edges() > 0:
        pagerank = nx.pagerank(graph, weight="weight")
        sample_size = min(100, graph.number_of_nodes())
        betweenness = nx.betweenness_centrality(
            graph,
            k=sample_size,
            weight="weight",
            normalized=True,
            seed=42,
        )
        closeness = nx.closeness_centrality(graph)
    else:
        pagerank = {node: 0 for node in graph.nodes()}
        betweenness = {node: 0 for node in graph.nodes()}
        closeness = {node: 0 for node in graph.nodes()}

    centrality_df = pd.DataFrame(
        {
            "scope_id": list(graph.nodes()),
            "provider": [graph.nodes[node]["provider"] for node in graph.nodes()],
            "scope": [graph.nodes[node]["scope"] for node in graph.nodes()],
            "resource": [graph.nodes[node]["resource"] for node in graph.nodes()],
            "access_level": [graph.nodes[node]["access_level"] for node in graph.nodes()],
            "sensitivity": [graph.nodes[node]["sensitivity"] for node in graph.nodes()],
            "degree": [degree.get(node, 0) for node in graph.nodes()],
            "weighted_degree": [weighted_degree.get(node, 0) for node in graph.nodes()],
            "pagerank": [pagerank.get(node, 0) for node in graph.nodes()],
            "betweenness_approx": [betweenness.get(node, 0) for node in graph.nodes()],
            "closeness": [closeness.get(node, 0) for node in graph.nodes()],
        }
    ).sort_values("pagerank", ascending=False)

    centrality_df.to_csv(output_dir / "scope_centrality_metrics.csv", index=False)

    print("\nTop central capabilities by PageRank")
    print("------------------------------------")
    print(centrality_df.head(10)[["provider", "scope", "pagerank", "degree"]].to_string(index=False))

    return centrality_df


def detect_communities(
    graph: nx.Graph,
    centrality_df: pd.DataFrame,
    output_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, float]:
    """Detect communities and export community summaries."""
    if graph.number_of_edges() == 0:
        raise ValueError("No edges. Cannot run community detection.")

    partition = community_louvain.best_partition(graph, weight="weight", random_state=42)
    modularity = community_louvain.modularity(partition, graph, weight="weight")

    community_df = pd.DataFrame(
        {
            "scope_id": list(partition.keys()),
            "community": list(partition.values()),
        }
    )

    centrality_communities_df = centrality_df.merge(community_df, on="scope_id", how="left")

    community_summary = (
        centrality_communities_df.sort_values("pagerank", ascending=False)
        .groupby("community")
        .agg(
            scope_count=("scope_id", "count"),
            providers=("provider", lambda x: ", ".join(sorted(set(x))[:6])),
            dominant_sensitivity=("sensitivity", lambda x: Counter(x).most_common(1)[0][0]),
            dominant_access=("access_level", lambda x: Counter(x).most_common(1)[0][0]),
            top_scope=("scope", "first"),
            avg_pagerank=("pagerank", "mean"),
            avg_degree=("degree", "mean"),
        )
        .reset_index()
        .sort_values("scope_count", ascending=False)
    )

    centrality_communities_df.to_csv(output_dir / "centrality_with_communities.csv", index=False)
    community_summary.to_csv(output_dir / "community_summary.csv", index=False)

    print("\nCommunity detection")
    print("-------------------")
    print(f"Communities: {community_df['community'].nunique()}")
    print(f"Modularity: {modularity:.4f}")

    return community_df, community_summary, modularity


def analyze_cross_provider_bridges(graph: nx.Graph, output_dir: Path) -> pd.DataFrame:
    """Identify and export cross-provider bridge edges."""
    bridge_edges = []

    for source, target, data in graph.edges(data=True):
        source_provider = graph.nodes[source]["provider"]
        target_provider = graph.nodes[target]["provider"]

        if source_provider == target_provider:
            continue

        bridge_edges.append(
            {
                "scope_a": graph.nodes[source]["scope"],
                "provider_a": source_provider,
                "scope_b": graph.nodes[target]["scope"],
                "provider_b": target_provider,
                "edge_types": data.get("edge_types", ""),
                "weight": data.get("weight", 1),
                "sensitivity_a": graph.nodes[source]["sensitivity"],
                "sensitivity_b": graph.nodes[target]["sensitivity"],
            }
        )

    bridge_df = (
        pd.DataFrame(bridge_edges).sort_values("weight", ascending=False)
        if bridge_edges
        else pd.DataFrame()
    )

    bridge_df.to_csv(output_dir / "cross_provider_bridges.csv", index=False)

    print("\nCross-provider bridge analysis")
    print("------------------------------")
    print(f"Cross-provider bridge edges: {len(bridge_df)}")

    return bridge_df


# ---------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------

def shorten_scope(scope: str, max_len: int = 45) -> str:
    """Shorten long scope names for figure labels."""
    scope = str(scope)

    if "googleapis.com/auth/" in scope:
        scope = scope.split("/auth/")[-1]

    if len(scope) > max_len:
        return scope[: max_len - 3] + "..."

    return scope


def generate_figures(
    scope_df: pd.DataFrame,
    graph: nx.Graph,
    centrality_df: pd.DataFrame,
    community_summary: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Generate publication-oriented figures."""
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Provider distribution
    plt.figure(figsize=(8, 5))
    scope_df["provider"].value_counts().plot(kind="bar")
    plt.xlabel("Provider")
    plt.ylabel("Number of capabilities")
    plt.title("Cross-provider OAuth capability distribution")
    plt.tight_layout()
    plt.savefig(figures_dir / "fig_provider_distribution.png", dpi=300)
    plt.close()

    # Top central capabilities
    top = centrality_df.head(20).copy()
    top["label"] = top["provider"] + " :: " + top["scope"].apply(shorten_scope)
    top = top.sort_values("pagerank")

    plt.figure(figsize=(10, 7))
    plt.barh(top["label"], top["pagerank"])
    plt.xlabel("PageRank")
    plt.ylabel("Capability")
    plt.title("Top central capabilities in the semantic topology")
    plt.tight_layout()
    plt.savefig(figures_dir / "fig_top_scopes_pagerank.png", dpi=300)
    plt.close()

    # Largest communities
    plt.figure(figsize=(9, 5))
    community_summary.head(20).sort_values("scope_count").plot(
        x="community",
        y="scope_count",
        kind="barh",
        legend=False,
        ax=plt.gca(),
    )
    plt.xlabel("Number of capabilities")
    plt.ylabel("Community")
    plt.title("Largest OAuth capability communities")
    plt.tight_layout()
    plt.savefig(figures_dir / "fig_community_sizes.png", dpi=300)
    plt.close()

    # Cleaner topology overview
    top_nodes = centrality_df.head(min(80, len(centrality_df)))["scope_id"].tolist()
    subgraph = graph.subgraph(top_nodes).copy()

    plt.figure(figsize=(14, 10))
    pos = nx.spring_layout(subgraph, seed=42, k=0.75)

    pagerank = dict(zip(centrality_df["scope_id"], centrality_df["pagerank"]))
    sizes = [250 + 7000 * pagerank.get(node, 0) for node in subgraph.nodes()]
    widths = [0.2 + 0.15 * subgraph[u][v].get("weight", 1) for u, v in subgraph.edges()]

    nx.draw_networkx_edges(subgraph, pos, alpha=0.25, width=widths)
    nx.draw_networkx_nodes(subgraph, pos, node_size=sizes, alpha=0.85)

    # Label only the 15 most central nodes to improve readability.
    label_nodes = centrality_df.head(15)["scope_id"].tolist()
    labels = {
        node: shorten_scope(graph.nodes[node]["scope"], max_len=28)
        for node in label_nodes
        if node in subgraph.nodes()
    }
    nx.draw_networkx_labels(subgraph, pos, labels=labels, font_size=8)

    plt.title("OAuth capability semantic topology: top central capabilities")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(figures_dir / "fig_semantic_topology_network.png", dpi=300)
    plt.close()

    print(f"Figures saved to: {figures_dir}")


# ---------------------------------------------------------------------
# Export summary
# ---------------------------------------------------------------------

def export_summary(
    scope_df: pd.DataFrame,
    graph: nx.Graph,
    community_df: pd.DataFrame,
    modularity: float,
    bridge_df: pd.DataFrame,
    output_dir: Path,
) -> Dict[str, object]:
    """Export a JSON summary file."""
    summary = {
        "total_scopes": int(len(scope_df)),
        "providers": int(scope_df["provider"].nunique()),
        "nodes": int(graph.number_of_nodes()),
        "edges": int(graph.number_of_edges()),
        "density": float(nx.density(graph)),
        "connected_components": int(nx.number_connected_components(graph)),
        "communities": int(community_df["community"].nunique()),
        "modularity": float(modularity),
        "cross_provider_bridges": int(len(bridge_df)),
    }

    with open(output_dir / "summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\nSummary")
    print("-------")
    print(json.dumps(summary, indent=2))

    return summary


# ---------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------

def main(output_dir: Path = OUTPUT_DIR) -> None:
    """Run the complete topology construction and analysis pipeline."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)

    scope_df = build_unified_scope_dictionary(output_dir)
    graph, _ = build_semantic_topology(scope_df, output_dir)

    compute_global_metrics(graph, output_dir)
    centrality_df = compute_centrality(graph, output_dir)
    community_df, community_summary, modularity = detect_communities(graph, centrality_df, output_dir)
    bridge_df = analyze_cross_provider_bridges(graph, output_dir)

    generate_figures(scope_df, graph, centrality_df, community_summary, output_dir)
    export_summary(scope_df, graph, community_df, modularity, bridge_df, output_dir)

    print(f"\nAll results saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
