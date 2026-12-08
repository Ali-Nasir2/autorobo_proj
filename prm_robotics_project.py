import argparse
import heapq
import math
import os
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np


Config = Tuple[float, float]
Point = Tuple[float, float]


@dataclass(frozen=True)
class CircleObstacle:
    x: float
    y: float
    radius: float


@dataclass
class PlanResult:
    success: bool
    raw_path: List[Config]
    smooth_path: List[Config]
    planning_time: float
    roadmap_nodes: List[Config]
    roadmap_edges: Dict[int, List[Tuple[int, float]]]


class TwoLinkPRMPlanner:
    """PRM planner for a planar two-link manipulator with q=(theta1, theta2)."""

    def __init__(
        self,
        link_lengths: Tuple[float, float] = (1.0, 0.85),
        obstacles: Optional[Sequence[CircleObstacle]] = None,
        rng_seed: int = 7,
        collision_resolution: int = 24,
    ) -> None:
        self.l1, self.l2 = link_lengths
        self.obstacles = list(obstacles) if obstacles else default_obstacles()
        self.bounds = ((0.0, math.pi), (0.0, math.pi))
        self.rng = np.random.default_rng(rng_seed)
        self.collision_resolution = collision_resolution

    def forward_kinematics(self, theta1: float, theta2: float) -> Tuple[Point, Point]:
        """Return the elbow and end-effector positions for absolute base angle theta1.

        The second link angle is relative to the first link, so its world-frame
        orientation is theta1 + theta2.
        """
        elbow = (self.l1 * math.cos(theta1), self.l1 * math.sin(theta1))
        ee = (
            elbow[0] + self.l2 * math.cos(theta1 + theta2),
            elbow[1] + self.l2 * math.sin(theta1 + theta2),
        )
        return elbow, ee

    @staticmethod
    def _point_segment_distance(point: Point, a: Point, b: Point) -> float:
        p = np.array(point, dtype=float)
        start = np.array(a, dtype=float)
        end = np.array(b, dtype=float)
        segment = end - start
        length_sq = float(np.dot(segment, segment))
        if length_sq == 0.0:
            return float(np.linalg.norm(p - start))
        t = float(np.clip(np.dot(p - start, segment) / length_sq, 0.0, 1.0))
        projection = start + t * segment
        return float(np.linalg.norm(p - projection))

    def is_collision(self, theta1: float, theta2: float) -> bool:
        """Return True if either robot link intersects any circular obstacle."""
        if not self._in_bounds((theta1, theta2)):
            return True
        base = (0.0, 0.0)
        elbow, ee = self.forward_kinematics(theta1, theta2)
        links = ((base, elbow), (elbow, ee))
        for obstacle in self.obstacles:
            center = (obstacle.x, obstacle.y)
            for link_start, link_end in links:
                if self._point_segment_distance(center, link_start, link_end) <= obstacle.radius:
                    return True
        return False

    def _in_bounds(self, q: Config) -> bool:
        return self.bounds[0][0] <= q[0] <= self.bounds[0][1] and self.bounds[1][0] <= q[1] <= self.bounds[1][1]

    def sample_free(self, n_samples: int) -> List[Config]:
        samples: List[Config] = []
        attempts = 0
        max_attempts = max(3000, n_samples * 80)
        while len(samples) < n_samples and attempts < max_attempts:
            attempts += 1
            q = (float(self.rng.uniform(0.0, math.pi)), float(self.rng.uniform(0.0, math.pi)))
            if not self.is_collision(*q):
                samples.append(q)
        if len(samples) < n_samples:
            raise RuntimeError(f"Only sampled {len(samples)} free configurations out of requested {n_samples}.")
        return samples

    @staticmethod
    def config_distance(a: Config, b: Config) -> float:
        return float(math.hypot(a[0] - b[0], a[1] - b[1]))

    def local_planner(self, a: Config, b: Config, step_size: float = 0.035) -> bool:
        distance = self.config_distance(a, b)
        steps = max(2, int(math.ceil(distance / step_size)))
        for t in np.linspace(0.0, 1.0, steps + 1):
            q = ((1.0 - t) * a[0] + t * b[0], (1.0 - t) * a[1] + t * b[1])
            if self.is_collision(*q):
                return False
        return True

    def build_roadmap(self, samples: List[Config], k: int) -> Dict[int, List[Tuple[int, float]]]:
        graph: Dict[int, List[Tuple[int, float]]] = {i: [] for i in range(len(samples))}
        for i, q in enumerate(samples):
            distances = sorted(
                ((self.config_distance(q, other), j) for j, other in enumerate(samples) if j != i),
                key=lambda item: item[0],
            )
            for distance, j in distances[:k]:
                if j in [neighbor for neighbor, _ in graph[i]]:
                    continue
                if self.local_planner(q, samples[j]):
                    graph[i].append((j, distance))
                    graph[j].append((i, distance))
        return graph

    def connect_query(self, graph: Dict[int, List[Tuple[int, float]]], nodes: List[Config], query_index: int, k: int) -> None:
        q = nodes[query_index]
        distances = sorted(
            ((self.config_distance(q, other), j) for j, other in enumerate(nodes) if j != query_index),
            key=lambda item: item[0],
        )
        graph.setdefault(query_index, [])
        for distance, j in distances[: max(k, 8)]:
            if self.local_planner(q, nodes[j]):
                graph[query_index].append((j, distance))
                graph.setdefault(j, []).append((query_index, distance))

    def dijkstra(self, graph: Dict[int, List[Tuple[int, float]]], start: int, goal: int) -> List[int]:
        queue: List[Tuple[float, int]] = [(0.0, start)]
        distances = {start: 0.0}
        parents: Dict[int, Optional[int]] = {start: None}
        while queue:
            current_cost, node = heapq.heappop(queue)
            if node == goal:
                break
            if current_cost > distances.get(node, float("inf")):
                continue
            for neighbor, weight in graph.get(node, []):
                new_cost = current_cost + weight
                if new_cost < distances.get(neighbor, float("inf")):
                    distances[neighbor] = new_cost
                    parents[neighbor] = node
                    heapq.heappush(queue, (new_cost, neighbor))
        if goal not in parents:
            return []
        path = []
        node: Optional[int] = goal
        while node is not None:
            path.append(node)
            node = parents[node]
        path.reverse()
        return path

    def smooth_path(self, path: List[Config], iterations: int = 120) -> List[Config]:
        if len(path) <= 2:
            return path[:]
        smoothed = path[:]
        for _ in range(iterations):
            if len(smoothed) <= 2:
                break
            i, j = sorted(self.rng.choice(len(smoothed), size=2, replace=False))
            if j <= i + 1:
                continue
            if self.local_planner(smoothed[i], smoothed[j]):
                smoothed = smoothed[: i + 1] + smoothed[j:]
        return smoothed

    def plan(self, start: Config, goal: Config, n_samples: int, k: int) -> PlanResult:
        if self.is_collision(*start):
            raise ValueError("Start configuration is in collision.")
        if self.is_collision(*goal):
            raise ValueError("Goal configuration is in collision.")

        tic = time.perf_counter()
        nodes = self.sample_free(n_samples)
        graph = self.build_roadmap(nodes, k)
        start_index = len(nodes)
        goal_index = len(nodes) + 1
        nodes.extend([start, goal])
        self.connect_query(graph, nodes, start_index, k)
        self.connect_query(graph, nodes, goal_index, k)
        index_path = self.dijkstra(graph, start_index, goal_index)
        raw_path = [nodes[i] for i in index_path]
        smooth_path = self.smooth_path(raw_path) if raw_path else []
        planning_time = time.perf_counter() - tic
        return PlanResult(bool(raw_path), raw_path, smooth_path, planning_time, nodes, graph)


def default_obstacles() -> List[CircleObstacle]:
    return [
        CircleObstacle(0.55, 0.55, 0.18),
        CircleObstacle(-0.25, 0.85, 0.20),
        CircleObstacle(-0.78, 0.42, 0.17),
        CircleObstacle(0.30, 1.25, 0.16),
    ]


def path_length(path: Sequence[Config]) -> float:
    return sum(TwoLinkPRMPlanner.config_distance(path[i], path[i + 1]) for i in range(len(path) - 1))


def interpolate_path(path: Sequence[Config], points_per_segment: int = 12) -> List[Config]:
    if not path:
        return []
    dense: List[Config] = []
    for a, b in zip(path[:-1], path[1:]):
        for t in np.linspace(0.0, 1.0, points_per_segment, endpoint=False):
            dense.append(((1.0 - t) * a[0] + t * b[0], (1.0 - t) * a[1] + t * b[1]))
    dense.append(path[-1])
    return dense


def make_output_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def plot_workspace(planner: TwoLinkPRMPlanner, configs: Sequence[Config], out_path: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6.0, 5.8))
    ax.set_aspect("equal", adjustable="box")
    reach = planner.l1 + planner.l2 + 0.1
    ax.set_xlim(-reach, reach)
    ax.set_ylim(-0.15, reach)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title)
    for obstacle in planner.obstacles:
        ax.add_patch(plt.Circle((obstacle.x, obstacle.y), obstacle.radius, color="#d1495b", alpha=0.8))
    colors = plt.cm.viridis(np.linspace(0.05, 0.95, len(configs)))
    for config, color in zip(configs, colors):
        elbow, ee = planner.forward_kinematics(*config)
        xs = [0.0, elbow[0], ee[0]]
        ys = [0.0, elbow[1], ee[1]]
        ax.plot(xs, ys, "-o", color=color, lw=2.3, ms=4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_cspace(planner: TwoLinkPRMPlanner, out_path: str, resolution: int = 180) -> None:
    theta1 = np.linspace(0.0, math.pi, resolution)
    theta2 = np.linspace(0.0, math.pi, resolution)
    occupied = np.zeros((resolution, resolution))
    for i, t1 in enumerate(theta1):
        for j, t2 in enumerate(theta2):
            occupied[j, i] = 1.0 if planner.is_collision(float(t1), float(t2)) else 0.0
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.imshow(
        occupied,
        origin="lower",
        extent=[0.0, math.pi, 0.0, math.pi],
        cmap="gray_r",
        interpolation="nearest",
        aspect="auto",
    )
    ax.set_xlabel(r"$\theta_1$ (rad)")
    ax.set_ylabel(r"$\theta_2$ (rad)")
    ax.set_title("Configuration space: white = free, black = collision")
    ax.set_xticks([0, math.pi / 2, math.pi], ["0", r"$\pi/2$", r"$\pi$"])
    ax.set_yticks([0, math.pi / 2, math.pi], ["0", r"$\pi/2$", r"$\pi$"])
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_roadmap_and_path(planner: TwoLinkPRMPlanner, result: PlanResult, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.set_xlim(0.0, math.pi)
    ax.set_ylim(0.0, math.pi)
    ax.set_xlabel(r"$\theta_1$ (rad)")
    ax.set_ylabel(r"$\theta_2$ (rad)")
    ax.set_title("PRM roadmap and planned path in configuration space")
    nodes = np.array(result.roadmap_nodes)
    for i, neighbors in result.roadmap_edges.items():
        for j, _ in neighbors:
            if i < j:
                ax.plot([nodes[i, 0], nodes[j, 0]], [nodes[i, 1], nodes[j, 1]], color="#b9c2cc", lw=0.35, zorder=1)
    ax.scatter(nodes[:-2, 0], nodes[:-2, 1], s=8, color="#2a9d8f", alpha=0.65, zorder=2, label="PRM samples")
    if result.raw_path:
        raw = np.array(result.raw_path)
        smooth = np.array(result.smooth_path)
        ax.plot(raw[:, 0], raw[:, 1], color="#f4a261", lw=1.5, marker="o", ms=3, label="Dijkstra path", zorder=4)
        ax.plot(smooth[:, 0], smooth[:, 1], color="#264653", lw=2.6, marker="o", ms=4, label="Smoothed path", zorder=5)
        ax.scatter([raw[0, 0]], [raw[0, 1]], color="#0077b6", s=70, marker="s", label="Start", zorder=6)
        ax.scatter([raw[-1, 0]], [raw[-1, 1]], color="#d00000", s=75, marker="*", label="Goal", zorder=6)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_motion_trace(planner: TwoLinkPRMPlanner, path: Sequence[Config], out_path: str) -> None:
    dense = interpolate_path(path, points_per_segment=10)
    representative = dense[:: max(1, len(dense) // 9)]
    plot_workspace(planner, representative, out_path, "Robot motion along the smoothed path")


def animate_motion(planner: TwoLinkPRMPlanner, path: Sequence[Config], out_path: str) -> None:
    dense = interpolate_path(path, points_per_segment=10)
    if not dense:
        return
    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    reach = planner.l1 + planner.l2 + 0.1
    ax.set_xlim(-reach, reach)
    ax.set_ylim(-0.15, reach)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Animated robot motion")
    for obstacle in planner.obstacles:
        ax.add_patch(plt.Circle((obstacle.x, obstacle.y), obstacle.radius, color="#d1495b", alpha=0.8))
    line, = ax.plot([], [], "-o", color="#264653", lw=3, ms=5)
    trace, = ax.plot([], [], color="#2a9d8f", lw=1.2, alpha=0.8)
    ee_history: List[Point] = []

    def update(frame: int):
        elbow, ee = planner.forward_kinematics(*dense[frame])
        line.set_data([0.0, elbow[0], ee[0]], [0.0, elbow[1], ee[1]])
        ee_history.append(ee)
        trace.set_data([p[0] for p in ee_history], [p[1] for p in ee_history])
        return line, trace

    anim = animation.FuncAnimation(fig, update, frames=len(dense), interval=55, blit=True)
    try:
        anim.save(out_path, writer="pillow", fps=18)
    except Exception:
        pass
    plt.close(fig)


def choose_random_free_pair(planner: TwoLinkPRMPlanner, min_distance: float = 1.3) -> Tuple[Config, Config]:
    for _ in range(500):
        start, goal = planner.sample_free(2)
        if planner.config_distance(start, goal) >= min_distance:
            return start, goal
    start, goal = planner.sample_free(2)
    return start, goal


def run_experiments(out_dir: str) -> None:
    make_output_dir(out_dir)
    planner = TwoLinkPRMPlanner(rng_seed=21)
    start = (0.10, 0.005)
    goal = (0.069, 1.93)

    plot_workspace(
        planner,
        [(0.08, 0.90), (1.10, 0.35), (3.00, 0.30)],
        os.path.join(out_dir, "workspace_examples.png"),
        "Workspace obstacles and representative manipulator configurations",
    )
    plot_cspace(planner, os.path.join(out_dir, "cspace.png"))

    main_result = planner.plan(start, goal, n_samples=260, k=8)
    plot_roadmap_and_path(planner, main_result, os.path.join(out_dir, "roadmap_path.png"))
    plot_motion_trace(planner, main_result.smooth_path, os.path.join(out_dir, "motion_trace.png"))
    animate_motion(planner, main_result.smooth_path, os.path.join(out_dir, "robot_motion.gif"))

    multi_fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True, sharey=True)
    for case, ax in enumerate(axes):
        result = None
        s = g = None
        for attempt in range(30):
            case_planner = TwoLinkPRMPlanner(rng_seed=100 + case * 1000 + attempt)
            candidate_start, candidate_goal = choose_random_free_pair(case_planner, min_distance=0.7)
            candidate_result = case_planner.plan(candidate_start, candidate_goal, n_samples=320, k=12)
            if candidate_result.success:
                s, g = candidate_start, candidate_goal
                result = candidate_result
                break
        ax.set_title(f"Random pair {case + 1}")
        ax.set_xlim(0.0, math.pi)
        ax.set_ylim(0.0, math.pi)
        ax.set_xlabel(r"$\theta_1$")
        if case == 0:
            ax.set_ylabel(r"$\theta_2$")
        ax.grid(True, alpha=0.25)
        if result and result.smooth_path and s and g:
            raw = np.array(result.raw_path)
            smooth = np.array(result.smooth_path)
            ax.plot(raw[:, 0], raw[:, 1], color="#f4a261", lw=1.0, alpha=0.8)
            ax.plot(smooth[:, 0], smooth[:, 1], color="#264653", lw=2.2, marker="o", ms=3)
            ax.scatter([s[0]], [s[1]], color="#0077b6", marker="s")
            ax.scatter([g[0]], [g[1]], color="#d00000", marker="*")
        else:
            ax.text(0.5 * math.pi, 0.5 * math.pi, "No path found", ha="center", va="center")
    multi_fig.tight_layout()
    multi_fig.savefig(os.path.join(out_dir, "multiple_paths.png"), dpi=180)
    plt.close(multi_fig)

    sample_values = [60, 120, 200, 320, 480]
    k_values = [5, 8, 12, 18]
    trials = 16

    sample_rows = []
    for n_samples in sample_values:
        successes = 0
        lengths = []
        times = []
        for trial in range(trials):
            exp_planner = TwoLinkPRMPlanner(rng_seed=1000 + 37 * trial + n_samples)
            try:
                result = exp_planner.plan(start, goal, n_samples=n_samples, k=8)
            except ValueError:
                continue
            successes += int(result.success)
            if result.success:
                lengths.append(path_length(result.smooth_path))
                times.append(result.planning_time)
        sample_rows.append(
            {
                "N": n_samples,
                "success_rate": successes / trials,
                "mean_length": float(np.mean(lengths)) if lengths else float("nan"),
                "mean_time": float(np.mean(times)) if times else float("nan"),
            }
        )

    k_rows = []
    for k in k_values:
        successes = 0
        lengths = []
        times = []
        edges = []
        for trial in range(trials):
            exp_planner = TwoLinkPRMPlanner(rng_seed=2000 + 41 * trial + k)
            result = exp_planner.plan(start, goal, n_samples=220, k=k)
            successes += int(result.success)
            edge_count = sum(len(v) for v in result.roadmap_edges.values()) / 2
            edges.append(edge_count)
            if result.success:
                lengths.append(path_length(result.smooth_path))
                times.append(result.planning_time)
        k_rows.append(
            {
                "k": k,
                "success_rate": successes / trials,
                "mean_length": float(np.mean(lengths)) if lengths else float("nan"),
                "mean_time": float(np.mean(times)) if times else float("nan"),
                "mean_edges": float(np.mean(edges)),
            }
        )

    with open(os.path.join(out_dir, "experiment_results.csv"), "w", encoding="utf-8") as f:
        f.write("study,parameter,success_rate,mean_smoothed_path_length,mean_time_seconds,mean_edges\n")
        for row in sample_rows:
            f.write(f"N,{row['N']},{row['success_rate']:.4f},{row['mean_length']:.4f},{row['mean_time']:.4f},\n")
        for row in k_rows:
            f.write(
                f"k,{row['k']},{row['success_rate']:.4f},{row['mean_length']:.4f},{row['mean_time']:.4f},{row['mean_edges']:.2f}\n"
            )

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.8))
    axes[0].plot([r["N"] for r in sample_rows], [r["success_rate"] for r in sample_rows], marker="o", color="#2a9d8f")
    axes[0].set_xlabel("Number of samples N")
    axes[0].set_ylabel("Success rate")
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(True, alpha=0.3)
    axes[1].plot([r["N"] for r in sample_rows], [r["mean_length"] for r in sample_rows], marker="o", color="#264653")
    axes[1].set_xlabel("Number of samples N")
    axes[1].set_ylabel("Mean smoothed path length")
    axes[1].grid(True, alpha=0.3)
    axes[2].plot([r["N"] for r in sample_rows], [r["mean_time"] for r in sample_rows], marker="o", color="#e76f51")
    axes[2].set_xlabel("Number of samples N")
    axes[2].set_ylabel("Mean time (s)")
    axes[2].grid(True, alpha=0.3)
    fig.suptitle("Effect of PRM sample count")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "sample_experiment.png"), dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.8))
    axes[0].plot([r["k"] for r in k_rows], [r["success_rate"] for r in k_rows], marker="o", color="#2a9d8f")
    axes[0].set_xlabel("Neighbor count k")
    axes[0].set_ylabel("Success rate")
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(True, alpha=0.3)
    axes[1].plot([r["k"] for r in k_rows], [r["mean_edges"] for r in k_rows], marker="o", color="#264653")
    axes[1].set_xlabel("Neighbor count k")
    axes[1].set_ylabel("Mean roadmap edges")
    axes[1].grid(True, alpha=0.3)
    axes[2].plot([r["k"] for r in k_rows], [r["mean_time"] for r in k_rows], marker="o", color="#e76f51")
    axes[2].set_xlabel("Neighbor count k")
    axes[2].set_ylabel("Mean time (s)")
    axes[2].grid(True, alpha=0.3)
    fig.suptitle("Effect of k-nearest neighbor count")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "k_experiment.png"), dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-link manipulator PRM project.")
    parser.add_argument("--out", default="figures", help="Directory for generated figures and CSV results.")
    args = parser.parse_args()
    run_experiments(args.out)
    print(f"Generated figures and experiment results in {args.out}")


if __name__ == "__main__":
    main()

