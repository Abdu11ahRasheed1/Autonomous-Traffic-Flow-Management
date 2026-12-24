"""
Network Topology for 7-Intersection Road Network
Sensors 2023, 23, 2373 - Figure 2 & Section 4.2
"""

from typing import Dict, List, Tuple
import math

class IntersectionNode:
    def __init__(self, node_id: str, x: float, y: float, name: str):
        self.node_id = node_id
        self.x = x
        self.y = y
        self.name = name
        self.neighbors: List[str] = []

class RoadEdge:
    def __init__(self, edge_id: str, u: str, v: str, length: float, lanes: int = 4, is_alternate: bool = False):
        self.edge_id = edge_id
        self.u = u  # from node
        self.v = v  # to node
        self.length = length
        self.lanes = lanes
        self.is_alternate = is_alternate
        # Speed limit in m/s (approx 13.89 m/s = 50 km/h)
        self.speed_limit = 13.89
        self.capacity = max(10, int(length * lanes / 7.5))  # max vehicles assuming 7.5m per car
        self.current_vehicles: List[str] = []
        self.queue_length = 0
        self.waiting_time = 0.0

    @property
    def density(self) -> float:
        return len(self.current_vehicles) / self.capacity if self.capacity > 0 else 0.0

    @property
    def free_flow_travel_time(self) -> float:
        return self.length / self.speed_limit

    def estimated_travel_time(self) -> float:
        """Estimated travel time taking into account current density and waiting time."""
        # BPR-like or queue-delay function
        congestion_factor = 1.0 + 0.15 * math.pow(self.density / 0.7, 4) if self.density > 0.4 else 1.0
        return self.free_flow_travel_time * congestion_factor + self.waiting_time


class TrafficNetworkTopology:
    def __init__(self):
        # 7 Intersections with normalized coordinates (scaled to standard canvas/grid)
        # I1: Top-Left (200, 100)
        # I2: Top-Right (800, 100) -> 600m
        # I3: Diagonal Junction (440, 260) -> 240m from I1
        # I4: Bottom-Left (200, 700) -> 600m south of I1
        # I5: Bottom-Center (500, 700) -> 300m east of I4
        # I6: Middle-Right (800, 400) -> 300m south of I2, 335m from I3
        # I7: Bottom-Right (800, 700) -> 300m south of I6, 300m east of I5
        self.nodes: Dict[str, IntersectionNode] = {
            "I1": IntersectionNode("I1", 200, 100, "Intersection 1 (NW)"),
            "I2": IntersectionNode("I2", 800, 100, "Intersection 2 (NE)"),
            "I3": IntersectionNode("I3", 440, 260, "Intersection 3 (Central Diagonal)"),
            "I4": IntersectionNode("I4", 200, 700, "Intersection 4 (SW)"),
            "I5": IntersectionNode("I5", 500, 700, "Intersection 5 (S-Center)"),
            "I6": IntersectionNode("I6", 800, 400, "Intersection 6 (E-Center)"),
            "I7": IntersectionNode("I7", 800, 700, "Intersection 7 (SE)"),
        }

        # Neighbors definition for MA2C agent communication (Equation 6 & 7)
        self.neighbor_map = {
            "I1": ["I2", "I3", "I4"],
            "I2": ["I1", "I6"],
            "I3": ["I1", "I5", "I6"],
            "I4": ["I1", "I5"],
            "I5": ["I4", "I3", "I7"],
            "I6": ["I2", "I3", "I7"],
            "I7": ["I6", "I5"]
        }
        for nid, nbrs in self.neighbor_map.items():
            self.nodes[nid].neighbors = nbrs

        # Road Edges (Bidirectional 8 lanes = 4 incoming, 4 outgoing)
        # Lengths from Table 1 & Figure 2:
        # I1 <-> I2: 600m
        # I1 <-> I4: 600m
        # I1 <-> I3: 240m (Diagonal)
        # I3 <-> I6: 335m (Diagonal)
        # I3 <-> I5: 335m (Diagonal)
        # I4 <-> I5: 300m
        # I5 <-> I7: 300m
        # I2 <-> I6: 300m
        # I6 <-> I7: 300m
        self.edges: Dict[str, RoadEdge] = {}
        self._add_bidirectional_edge("I1", "I2", 600.0, is_alternate=False)
        self._add_bidirectional_edge("I1", "I4", 600.0, is_alternate=False)
        self._add_bidirectional_edge("I1", "I3", 240.0, is_alternate=True)
        self._add_bidirectional_edge("I3", "I6", 335.0, is_alternate=True)
        self._add_bidirectional_edge("I3", "I5", 335.0, is_alternate=True)
        self._add_bidirectional_edge("I4", "I5", 300.0, is_alternate=False)
        self._add_bidirectional_edge("I5", "I7", 300.0, is_alternate=False)
        self._add_bidirectional_edge("I2", "I6", 300.0, is_alternate=False)
        self._add_bidirectional_edge("I6", "I7", 300.0, is_alternate=False)

        # External entry/exit links (125m transmission incoming/outgoing)
        self.external_links = [
            ("ENTRY_NW", "I1", 125.0),
            ("ENTRY_N", "I2", 125.0),
            ("ENTRY_SW", "I4", 125.0),
            ("ENTRY_SE", "I7", 125.0),
            ("I2", "EXIT_N", 125.0),
            ("I4", "EXIT_S", 125.0),
            ("I7", "EXIT_E", 125.0),
        ]
        for u, v, l in self.external_links:
            edge_id = f"{u}->{v}"
            self.edges[edge_id] = RoadEdge(edge_id, u, v, l, lanes=4)

    def _add_bidirectional_edge(self, u: str, v: str, length: float, is_alternate: bool):
        e1 = f"{u}->{v}"
        e2 = f"{v}->{u}"
        self.edges[e1] = RoadEdge(e1, u, v, length, lanes=4, is_alternate=is_alternate)
        self.edges[e2] = RoadEdge(e2, v, u, length, lanes=4, is_alternate=is_alternate)

    def get_outgoing_edges(self, node_id: str) -> List[RoadEdge]:
        return [e for e in self.edges.values() if e.u == node_id]

    def get_incoming_edges(self, node_id: str) -> List[RoadEdge]:
        return [e for e in self.edges.values() if e.v == node_id]

    def get_network_state_dict(self) -> Dict:
        """Serialize current state of intersections and edges for frontend UI."""
        edge_data = {}
        for eid, e in self.edges.items():
            density = e.density
            # Color coding from Figure 8:
            # Grey: 0% traffic (density < 0.1)
            # Green: 25% traffic (0.1 <= density < 0.35)
            # Yellow: 50% traffic (0.35 <= density < 0.6)
            # Orange: 70% traffic (0.6 <= density < 0.8)
            # Red: 90% traffic (density >= 0.8)
            if density < 0.15:
                color = "#9e9e9e"  # Grey
            elif density < 0.35:
                color = "#4caf50"  # Green
            elif density < 0.60:
                color = "#ffeb3b"  # Yellow
            elif density < 0.80:
                color = "#ff9800"  # Orange
            else:
                color = "#f44336"  # Red

            thickness = max(2, int(2 + e.waiting_time / 4.0))

            edge_data[eid] = {
                "u": e.u,
                "v": e.v,
                "length": e.length,
                "density": round(density, 3),
                "queue_length": e.queue_length,
                "waiting_time": round(e.waiting_time, 1),
                "vehicle_count": len(e.current_vehicles),
                "color": color,
                "thickness": thickness,
                "is_alternate": e.is_alternate
            }

        node_data = {}
        for nid, node in self.nodes.items():
            node_data[nid] = {
                "id": nid,
                "x": node.x,
                "y": node.y,
                "name": node.name,
                "neighbors": node.neighbors
            }

        return {"nodes": node_data, "edges": edge_data}
