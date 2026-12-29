"""
Module II (Uninformed Search Strategies) - Comparison & Grid Visualization Utilities.

Implements:
  (a) Syllabus Module II (Week 2 Lab): Complexity/completeness/optimality table and
      step-by-step animated grid visualization tool for uninformed search strategies.
  (b) Plain idea: Renders the 12x10 smart-home floor plan with explored, frontier, current,
      wall, obstacle, hazard, and solution-path cells so students can compare BFS, DFS, UCS,
      DLS, and IDDFS side by side.
  (c) Complexity: O(W*H) per frame render; O(num_algorithms) comparison orchestration.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from homeai.m02_uninformed.bfs import breadth_first_search
from homeai.m02_uninformed.dfs import depth_first_search
from homeai.m02_uninformed.dls import depth_limited_search
from homeai.m02_uninformed.iddfs import iterative_deepening_dfs
from homeai.m02_uninformed.problem import Problem, SearchResult
from homeai.m02_uninformed.ucs import uniform_cost_search


ALGORITHM_PROPERTIES: list[dict[str, str]] = [
    {"Algorithm": "BFS", "Complete?": "Yes (finite b)", "Optimal?": "Yes (unit step cost)", "Time": "O(b^d)", "Space": "O(b^d)"},
    {"Algorithm": "DFS", "Complete?": "No (tree) / Yes (finite graph)", "Optimal?": "No", "Time": "O(b^m)", "Space": "O(b*m) tree / O(|V|) graph"},
    {"Algorithm": "UCS", "Complete?": "Yes (step cost >= eps > 0)", "Optimal?": "Yes", "Time": "O(b^(1+C*/eps))", "Space": "O(b^(1+C*/eps))"},
    {"Algorithm": "DLS(l)", "Complete?": "No (if l < d)", "Optimal?": "No", "Time": "O(b^l)", "Space": "O(b*l)"},
    {"Algorithm": "IDDFS", "Complete?": "Yes (finite b)", "Optimal?": "Yes (unit step cost)", "Time": "O(b^d)", "Space": "O(b*d)"},
]


def compare_uninformed_algorithms(
    problem: Problem,
    dls_limit: int = 12,
    iddfs_max_depth: int = 24,
) -> list[SearchResult]:
    """Run BFS, DFS, UCS, DLS, and IDDFS on the same Problem instance."""
    return [
        breadth_first_search(problem, graph_search=True, record_history=True),
        depth_first_search(problem, graph_search=True, record_history=True),
        uniform_cost_search(problem, graph_search=True, record_history=True),
        depth_limited_search(problem, limit=dls_limit, record_history=True),
        iterative_deepening_dfs(problem, max_depth=iddfs_max_depth, record_history=True),
    ]


def results_to_table_rows(results: list[SearchResult]) -> list[dict[str, Any]]:
    return [
        {
            "Algorithm": r.algorithm,
            "Found": r.found,
            "Status": r.status,
            "Steps": len(r.actions),
            "Path Cost": r.path_cost,
            "Nodes Generated": r.nodes_generated,
            "Nodes Expanded": r.nodes_expanded,
            "Max Frontier": r.max_frontier_size,
            "Max Depth": r.max_depth,
            "Time (ms)": round(r.runtime_ms, 3),
        }
        for r in results
    ]


def render_grid_search_figure(
    *,
    width: int,
    height: int,
    walls: set[tuple[int, int]],
    obstacles: set[tuple[int, int]],
    blocked: set[tuple[int, int]],
    exits: list[tuple[int, int]],
    start: tuple[int, int],
    goal: tuple[int, int] | None,
    result: SearchResult,
    step_index: int | None = None,
    title: str | None = None,
) -> plt.Figure:
    """Create a Matplotlib grid figure visualizing search frontier, explored, and path."""
    # Color codes: 0=free, 1=wall, 2=obstacle, 3=hazard/blocked, 4=explored, 5=frontier, 6=path, 7=current
    grid = np.zeros((height, width), dtype=int)
    for x, y in walls:
        grid[y, x] = 1
    for x, y in obstacles:
        grid[y, x] = 2
    for x, y in blocked:
        grid[y, x] = 3

    if step_index is not None and result.history:
        idx = max(0, min(step_index, len(result.history) - 1))
        frame = result.history[idx]
        for x, y in frame.get("explored", []):
            grid[y, x] = 4
        for x, y in frame.get("frontier", []):
            grid[y, x] = 5
        cx, cy = frame["current"]
        grid[cy, cx] = 7
    else:
        if result.history:
            last = result.history[-1]
            for x, y in last.get("explored", []):
                grid[y, x] = 4
            for x, y in last.get("frontier", []):
                grid[y, x] = 5
        for x, y in result.states:
            grid[y, x] = 6

    cmap_colors = [
        "#f8fafc",  # 0 free
        "#1e293b",  # 1 wall
        "#94a3b8",  # 2 obstacle
        "#ef4444",  # 3 blocked/hazard
        "#bfdbfe",  # 4 explored
        "#fde68a",  # 5 frontier
        "#22c55e",  # 6 path
        "#f97316",  # 7 current
    ]
    from matplotlib.colors import ListedColormap
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    cmap = ListedColormap(cmap_colors)
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=7, origin="upper")

    ax.set_xticks(np.arange(-0.5, width, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, height, 1), minor=True)
    ax.grid(which="minor", color="#cbd5e1", linestyle="-", linewidth=0.6)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_xticks(range(width))
    ax.set_yticks(range(height))

    ax.text(start[0], start[1], "S", ha="center", va="center", fontweight="bold", color="#0f172a")
    if goal is not None:
        ax.text(goal[0], goal[1], "G", ha="center", va="center", fontweight="bold", color="#0f172a")
    for ex, ey in exits:
        ax.text(ex, ey, "E", ha="center", va="center", fontsize=8, fontweight="bold", color="#14532d")

    ax.set_title(title or f"{result.algorithm} | Found={result.found} | Cost={result.path_cost} | Exp={result.nodes_expanded}")
    patches = [
        mpatches.Patch(color="#1e293b", label="Wall"),
        mpatches.Patch(color="#ef4444", label="Hazard"),
        mpatches.Patch(color="#bfdbfe", label="Explored"),
        mpatches.Patch(color="#fde68a", label="Frontier"),
        mpatches.Patch(color="#22c55e", label="Path"),
    ]
    ax.legend(handles=patches, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=5, fontsize=8)
    plt.tight_layout()
    return fig
