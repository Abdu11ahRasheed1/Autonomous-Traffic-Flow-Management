"""
Configuration and Parameters directly from Sensors 2023, 23, 2373:
"Multi-Agent Reinforcement Learning for Traffic Flow Management of Autonomous Vehicles"
Table 1 (Simulation Parameters) & Table 2 (Training Parameters)
"""

# Table 1: Simulation Parameters
SIMULATION_CONFIG = {
    "num_intersections": 7,
    "num_traffic_lights": 7,
    "num_lane_area_detectors": 14,
    "num_rerouters": 29,
    "green_duration": 4,      # seconds
    "yellow_duration": 2,     # seconds
    "pretimed_cycle_time": 90,# seconds
    "detector_distance": 75,  # meters
    "num_vehicles_per_episode": 7200,
    "simulation_time": 13076, # seconds
    "transmission_range_incoming": 125,       # m
    "transmission_range_intersections": 600,  # m (600m / 300m)
    "transmission_range_alternate": 240,     # m (240m / 335m)
    "lanes_per_road": 8,      # 4 incoming + 4 outgoing
}

# Table 2: Training Parameters
TRAINING_CONFIG = {
    "gui": True,
    "num_episodes": 200,
    "batch_size": 100,
    "memory_size": 10000,
    "reward_scale": 1.0,
    "loss_function": "MSE",
    "training_strategy": "Centralized",  # Centralized Training with Decentralized Execution
    "gamma": 0.99,
    "fc_wave": 128,
    "fc_wait": 32,
    "fc_neighbor": 64,
    "lstm_hidden": 64,
    "actor_hidden": 32,
    "critic_hidden": 32,
    "actor_lr": 0.01,
    "critic_lr": 0.01,
    "optimizer": "rmsprop",
    "epsilon_start": 0.9,
    "epsilon_end": 0.01,
    "epsilon_decay": 200,
    "entropy_beta": 0.01,
}

# Density Thresholds for Algorithm 3 (Dynamic Rerouting)
REROUTING_CONFIG = {
    "critical_density": 0.45,  # dc
    "jam_density": 0.75,       # dj
}

# Benchmark Experimental Results from Section 5 & Figure 7
PAPER_BENCHMARKS = {
    "baseline_pretimed": {
        "travel_time": 13076,
        "label": "Without MARL and Rerouting (Pre-timed)"
    },
    "ia2c_no_rerouting": {
        "travel_time": 11375,
        "label": "With IA2C (Without Rerouting)"
    },
    "ia2c_with_rerouting": {
        "travel_time": 10152,
        "improvement_pct": 17.0,
        "label": "With IA2C + Dijkstra Rerouting"
    },
    "ma2c_no_rerouting": {
        "travel_time": 9564,
        "improvement_pct": 26.0,
        "label": "With MA2C (Without Rerouting)"
    },
    "ma2c_with_rerouting": {
        "travel_time": 8036,
        "improvement_pct": 38.0,
        "label": "With MA2C + Dijkstra Rerouting"
    }
}
