"""
Dynamic Traffic Routing using ACO — Visual + Iteration Statistics

Features added per user request:
- Randomized SOURCE/TARGET and edge base costs each run (so routes differ every run)
- Dynamic edge congestion simulation
- Ant Colony Optimization (pheromone trails, evaporation, heuristic)
- 3-panel live visualization:
    * Left: network (red = congested, blue = current best path)
    * Right-top: iteration statistics (text block)
    * Right-bottom: best-cost evolution plot
- Legend explaining colors and styles

Run:
    pip install networkx numpy matplotlib
    python route_dynamic_visual_stats.py

Tweak parameters under PARAMETERS
"""

import random
import math
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# -------------------------- PARAMETERS ----------------------------------
NUM_NODES = 24
AVG_DEGREE = 3
SEED = None  # None => randomize every run (makes routes differ each run)

# Problem (will randomize source/target each run)
SOURCE = None
TARGET = None

# ACO parameters
NUM_ANTS = 60
ALPHA = 1.0
BETA = 3.0
RHO = 0.12
Q = 1.0
INITIAL_PHER = 1.0
ANT_STEPS_LIMIT = 200
ITERATIONS = 200

# Dynamics
EDGE_CONGESTION_PROB = 0.14
CONGESTION_MAG = 3.5
CONGESTION_DURATION = (3, 12)

# Visualization
FIGSIZE = (16, 8)
DRAW_EVERY = 1
PAUSE_TIME = 0.05

# -------------------------- UTILITIES ----------------------------------

def edge_key(u, v):
    return (min(u, v), max(u, v))

class EdgeState:
    def __init__(self, base_cost: float):
        self.base_cost = float(base_cost)
        self.congested = False
        self.remaining = 0
    def current_cost(self):
        return self.base_cost * (CONGESTION_MAG if self.congested else 1.0)

class DynamicNetwork:
    def __init__(self, n_nodes=NUM_NODES, avg_degree=AVG_DEGREE, G: nx.Graph=None):
        if G is None:
            self.G = self._generate_random_graph(n_nodes, avg_degree)
        else:
            self.G = G.copy()
        self.edge_state = {}
        for u, v, data in self.G.edges(data=True):
            w = float(data.get('weight', random.uniform(1.0, 10.0)))
            self.edge_state[edge_key(u,v)] = EdgeState(w)
            self.G[u][v]['base_weight'] = w

    def _generate_random_graph(self, n, avg_degree):
        p = min(0.95, max(0.05, avg_degree / max(1, n - 1)))
        G = nx.erdos_renyi_graph(n, p, seed=SEED)
        # ensure connectivity
        if not nx.is_connected(G):
            components = list(nx.connected_components(G))
            for i in range(1, len(components)):
                a = random.choice(list(components[0]))
                b = random.choice(list(components[i]))
                G.add_edge(a, b)
        for u, v in G.edges():
            G[u][v]['weight'] = random.uniform(1.0, 10.0)
        return G

    def neighbors(self, n):
        return list(self.G.neighbors(n))

    def current_cost(self, u, v):
        return self.edge_state[edge_key(u, v)].current_cost()

    def step_dynamics(self):
        for st in self.edge_state.values():
            if st.congested:
                st.remaining -= 1
                if st.remaining <= 0:
                    st.congested = False
                    st.remaining = 0
            else:
                if random.random() < EDGE_CONGESTION_PROB:
                    st.congested = True
                    st.remaining = random.randint(*CONGESTION_DURATION)

    def get_edge_costs(self):
        return {e: st.current_cost() for e, st in self.edge_state.items()}

# -------------------------- ACO ----------------------------------------

class AntColonyOptimizer:
    def __init__(self, net: DynamicNetwork):
        self.net = net
        self.pheromone = {e: INITIAL_PHER for e in self.net.edge_state.keys()}

    def heuristic(self, u, v):
        return 1.0 / (self.net.current_cost(u, v) + 1e-9)

    def _choose_next(self, current, visited):
        nbrs = [n for n in self.net.neighbors(current) if n not in visited]
        if not nbrs:
            return None
        weights = []
        for n in nbrs:
            e = edge_key(current, n)
            tau = (self.pheromone[e] ** ALPHA)
            eta = (self.heuristic(current, n) ** BETA)
            weights.append(tau * eta)
        s = sum(weights)
        if s <= 0:
            return random.choice(nbrs)
        probs = [w / s for w in weights]
        return random.choices(nbrs, weights=probs, k=1)[0]

    def path_cost(self, path):
        return sum(self.net.current_cost(path[i], path[i+1]) for i in range(len(path)-1))

    def run_epoch(self, source, target):
        all_paths = []
        all_costs = []
        all_lengths = []
        for _ in range(NUM_ANTS):
            path = [source]
            visited = {source}
            steps = 0
            while path[-1] != target and steps < ANT_STEPS_LIMIT:
                nxt = self._choose_next(path[-1], visited)
                if nxt is None:
                    break
                path.append(nxt)
                visited.add(nxt)
                steps += 1
            if path[-1] == target:
                c = self.path_cost(path)
                all_paths.append(path)
                all_costs.append(c)
                all_lengths.append(len(path))
        # evaporate
        for e in list(self.pheromone.keys()):
            self.pheromone[e] *= (1.0 - RHO)
        # deposit
        for path, cost in zip(all_paths, all_costs):
            deposit = Q / (cost + 1e-9)
            for i in range(len(path)-1):
                e = edge_key(path[i], path[i+1])
                self.pheromone[e] += deposit
        # stats
        stats = {
            'paths_found': len(all_paths),
            'success_rate': (len(all_paths) / NUM_ANTS) if NUM_ANTS>0 else 0,
            'best_cost': (min(all_costs) if all_costs else float('inf')),
            'avg_cost': (sum(all_costs)/len(all_costs) if all_costs else float('inf')),
            'avg_path_length': (sum(all_lengths)/len(all_lengths) if all_lengths else 0)
        }
        return all_paths, stats

    def greedy_from_pheromone(self, source, target):
        current = source
        path = [current]
        visited = {current}
        for _ in range(len(self.net.G.nodes())*2):
            nbrs = [n for n in self.net.neighbors(current) if n not in visited]
            if not nbrs:
                break
            scores = []
            for n in nbrs:
                e = edge_key(current, n)
                scores.append((self.pheromone[e] ** ALPHA) * (self.heuristic(current, n) ** BETA))
            idx = int(np.argmax(scores))
            current = nbrs[idx]
            path.append(current)
            visited.add(current)
            if current == target:
                break
        if path[-1] != target:
            return None, float('inf')
        return path, self.path_cost(path)

# -------------------------- RUN & VISUALIZATION -------------------------

def build_new_run():
    # optional seed to vary layout/weights each run
    if SEED is not None:
        random.seed(SEED)
        np.random.seed(SEED)
    else:
        random.seed()
        np.random.seed(None)

    net = DynamicNetwork()
    # randomize SOURCE and TARGET (distinct)
    nodes = list(net.G.nodes())
    s, t = random.sample(nodes, 2)
    global SOURCE, TARGET
    SOURCE, TARGET = s, t
    aco = AntColonyOptimizer(net)
    # compute layout once per run
    pos = nx.spring_layout(net.G, seed=random.randint(0,10000))
    return net, aco, pos


def draw_iteration(net, aco, pos, best_global, best_cost_global, best_history, iteration, stats_dict, ax_net, ax_stats, ax_plot):
    ax_net.clear(); ax_stats.clear(); ax_plot.clear()
    G = net.G
    # nodes
    nx.draw_networkx_nodes(G, pos, node_size=220, node_color='lightblue', ax=ax_net)
    nx.draw_networkx_labels(G, pos, font_size=8, ax=ax_net)

    # edges: widths from pheromone
    pher_vals = np.array(list(aco.pheromone.values()))
    ph_max = pher_vals.max() if pher_vals.size>0 else 1.0

    normal_edges = []
    congested_edges = []
    widths_normal = []
    for u, v in G.edges():
        k = edge_key(u, v)
        w = 0.5 + 4.0 * (aco.pheromone.get(k, INITIAL_PHER) / ph_max)
        if net.edge_state[k].congested:
            congested_edges.append((u, v));
        else:
            normal_edges.append((u, v)); widths_normal.append(w)

    nx.draw_networkx_edges(G, pos, edgelist=normal_edges, ax=ax_net, edge_color='#777777', width=widths_normal)
    nx.draw_networkx_edges(G, pos, edgelist=congested_edges, ax=ax_net, edge_color='red', style='dashed', width=2.5)

    # draw best path if exists
    if best_global:
        path_edges = [(best_global[i], best_global[i+1]) for i in range(len(best_global)-1)]
        nx.draw_networkx_edges(G, pos, edgelist=path_edges, ax=ax_net, edge_color='blue', width=3.5)

    # annotate source/target
    ax_net.scatter([pos[SOURCE][0]], [pos[SOURCE][1]], s=300, c='green', marker='o', label='SOURCE')
    ax_net.scatter([pos[TARGET][0]], [pos[TARGET][1]], s=300, c='orange', marker='X', label='TARGET')

    ax_net.set_title('Dynamic Network (red = congested)')
    ax_net.axis('off')

    # Stats panel text
    stats_text = f"""
=== Iteration Statistics ===

Iteration: {iteration}/{ITERATIONS}

Paths Found: {stats_dict['paths_found']}/{NUM_ANTS}
Success Rate: {stats_dict['success_rate']*100:.1f}%

Best Cost: {stats_dict['best_cost']:.3f}
Avg Cost: {stats_dict['avg_cost']:.3f}
Avg Path Length: {stats_dict['avg_path_length']:.1f}

Pheromone Variance: {np.var(list(aco.pheromone.values())):.3f}

Congested Edges: {sum(1 for st in net.edge_state.values() if st.congested)}
Total Edges: {len(net.edge_state)}
"""
    ax_stats.text(0.02, 0.98, stats_text, transform=ax_stats.transAxes, fontsize=10, verticalalignment='top', fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.6))
    ax_stats.axis('off')

    # cost evolution
    ax_plot.plot(best_history, '-o', color='tab:blue')
    ax_plot.set_title('Best Cost over Iterations')
    ax_plot.set_xlabel('Iteration')
    ax_plot.set_ylabel('Cost')
    ax_plot.grid(True)

    # legend
    legend_patches = [Patch(facecolor='#777777', edgecolor='k', label='Normal edge'), Patch(facecolor='red', label='Congested edge'), Patch(facecolor='blue', label='Best path'), Patch(facecolor='green', label='Source'), Patch(facecolor='orange', label='Target')]
    ax_net.legend(handles=legend_patches, loc='upper right')

# -------------------------- MAIN ----------------------------------------

def main():
    net, aco, pos = build_new_run()
    best_global = None
    best_cost_global = float('inf')
    best_history = []

    fig = plt.figure(figsize=FIGSIZE)
    gs = fig.add_gridspec(2, 2, width_ratios=[2, 1])
    ax_net = fig.add_subplot(gs[:, 0])
    ax_stats = fig.add_subplot(gs[0, 1])
    ax_plot = fig.add_subplot(gs[1, 1])

    plt.ion()

    for it in range(1, ITERATIONS + 1):
        # dynamic changes
        net.step_dynamics()
        # run epoch
        paths, stats = aco.run_epoch(SOURCE, TARGET)

        # combine stats
        stats_combined = stats.copy()
        stats_combined['avg_cost'] = stats_combined['avg_cost'] if stats_combined['avg_cost'] != float('inf') else 0.0
        # pheromone variance computed in draw

        # determine best from ants via greedy on pheromone too
        gpath, gcost = aco.greedy_from_pheromone(SOURCE, TARGET)
        # update best
        if gpath is not None and gcost < best_cost_global:
            best_global = gpath; best_cost_global = gcost

        best_history.append(best_cost_global if best_global else float('inf'))

        # draw
        if it % DRAW_EVERY == 0 or it == 1:
            draw_iteration(net, aco, pos, best_global, best_cost_global, best_history, it, stats_combined, ax_net, ax_stats, ax_plot)
            plt.pause(PAUSE_TIME)

    plt.ioff()
    plt.show()

if __name__ == '__main__':
    main()
