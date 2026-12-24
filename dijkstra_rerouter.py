"""
Dijkstra Dynamic Rerouting Engine
Implements Algorithm 3 from Sensors 2023, 23, 2373:
"Routing of vehicles to alternate paths"
"""

import heapq
from typing import Dict, List, Tuple, Optional
from network_topology import TrafficNetworkTopology, RoadEdge
from config import REROUTING_CONFIG

class DijkstraRouter:
    def __init__(self, topology: TrafficNetworkTopology):
        self.topology = topology
        self.critical_density = REROUTING_CONFIG["critical_density"]  # dc
        self.jam_density = REROUTING_CONFIG["jam_density"]            # dj

    def get_shortest_path(self, origin: str, destination: str, dynamic_weights: bool = True) -> Tuple[List[str], float]:
        """
        Dijkstra's shortest path algorithm.
        Returns path as list of node IDs and expected total travel time (seconds).
        """
        distances: Dict[str, float] = {node: float('inf') for node in self.topology.nodes}
        distances[origin] = 0.0
        previous_nodes: Dict[str, Optional[str]] = {node: None for node in self.topology.nodes}
        pq: List[Tuple[float, str]] = [(0.0, origin)]

        while pq:
            current_dist, current_node = heapq.heappop(pq)

            if current_dist > distances[current_node]:
                continue

            if current_node == destination:
                break

            for edge in self.topology.get_outgoing_edges(current_node):
                neighbor = edge.v
                if neighbor not in distances:
                    continue

                edge_cost = edge.estimated_travel_time() if dynamic_weights else edge.free_flow_travel_time
                new_dist = current_dist + edge_cost

                if new_dist < distances[neighbor]:
                    distances[neighbor] = new_dist
                    previous_nodes[neighbor] = current_node
                    heapq.heappush(pq, (new_dist, neighbor))

        # Reconstruct path
        path = []
        curr = destination
        while curr is not None:
            path.append(curr)
            curr = previous_nodes[curr]
        path.reverse()

        if path and path[0] == origin:
            return path, distances[destination]
        return [], float('inf')

    def get_all_alternate_paths(self, origin: str, destination: str, max_paths: int = 3) -> List[Tuple[List[str], float]]:
        """
        Computes k-shortest alternative paths (Yen's or constrained DFS/Dijkstra).
        """
        paths = []
        shortest, cost = self.get_shortest_path(origin, destination, dynamic_weights=False)
        if shortest:
            paths.append((shortest, cost))

        # Find alternate paths avoiding the bottleneck edge
        for i in range(len(shortest) - 1):
            u, v = shortest[i], shortest[i+1]
            edge_id = f"{u}->{v}"
            original_edge = self.topology.edges.get(edge_id)
            if not original_edge:
                continue

            # Temporarily penalize this edge
            temp_waiting = original_edge.waiting_time
            original_edge.waiting_time += 9999.0

            alt_path, alt_cost = self.get_shortest_path(origin, destination, dynamic_weights=True)
            original_edge.waiting_time = temp_waiting

            if alt_path and alt_path not in [p[0] for p in paths]:
                # calculate realistic cost
                real_cost = self.calculate_path_travel_time(alt_path)
                paths.append((alt_path, real_cost))
                if len(paths) >= max_paths:
                    break

        return sorted(paths, key=lambda x: x[1])

    def calculate_path_travel_time(self, path: List[str]) -> float:
        total_time = 0.0
        for i in range(len(path) - 1):
            u, v = path[i], path[i+1]
            edge = self.topology.edges.get(f"{u}->{v}")
            if edge:
                total_time += edge.estimated_travel_time()
        return total_time

    def evaluate_rerouting(self, current_node: str, destination: str, current_path: List[str]) -> Tuple[bool, List[str], str]:
        """
        Implements Algorithm 3 decision rules:
        - Checks density d
        - If d >= critical_density dc: computes wait time Wt and updated time Ut = Wt + Xt
        - If d >= jam_density dj and Ut(Sp) > Ap1: reroute to alternate path Ap1
        """
        if len(current_path) < 2 or current_node not in current_path:
            return False, current_path, "No active route"

        idx = current_path.index(current_node)
        if idx >= len(current_path) - 1:
            return False, current_path, "At destination"

        next_node = current_path[idx + 1]
        current_edge = self.topology.edges.get(f"{current_node}->{next_node}")

        if not current_edge:
            return False, current_path, "Invalid edge"

        d = current_edge.density

        # Rule 10-12: while d < dc: wait on same route
        if d < self.critical_density:
            return False, current_path, f"Density normal ({d:.2f} < {self.critical_density})"

        # Rule 13-17: if d >= dc: calculate Wt and Ut
        wt = current_edge.waiting_time
        xt = current_edge.free_flow_travel_time
        ut = wt + xt

        # Rule 18-22: while d >= dj: check if Ut(Sp) > Ap1
        alternates = self.get_all_alternate_paths(current_node, destination, max_paths=3)
        if len(alternates) > 1:
            best_alt_path, best_alt_time = alternates[1]  # Ap1
            if d >= self.jam_density and ut > best_alt_time:
                # Reroute vehicle to alternate path
                new_full_path = current_path[:idx] + best_alt_path
                return True, new_full_path, f"REROUTED: Congestion {d:.2f} >= {self.jam_density}, Ut({ut:.1f}s) > Ap1({best_alt_time:.1f}s)"

        return False, current_path, f"High density {d:.2f}, but current path remains optimal"
