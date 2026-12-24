"""
FastAPI Server & REST API
Multi-Agent Reinforcement Learning for Traffic Flow Management of Autonomous Vehicles
Sensors 2023, 23, 2373
"""

from fastapi import FastAPI, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
import os
import uvicorn
from typing import Optional, Dict

from traffic_simulator import TrafficSimulationEngine
from training_evaluation import ResearchEvaluationBenchmark
from ia2c_agent import IA2CAgent
from ma2c_agent import MA2CAgent

app = FastAPI(title="MARL Traffic Flow Management - Sensors 2023, 23, 2373")

static_dir = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")

# Instantiate simulation engine and MARL agents
sim_engine = TrafficSimulationEngine(mode="ma2c_reroute")
benchmark_service = ResearchEvaluationBenchmark()

# Initialize IA2C agents for 7 intersections
ia2c_agents = {nid: IA2CAgent(agent_id=nid) for nid in sim_engine.topology.nodes}

# Initialize MA2C agents for 7 intersections with neighbors
ma2c_agents = {
    nid: MA2CAgent(agent_id=nid, neighbors=sim_engine.topology.nodes[nid].neighbors)
    for nid in sim_engine.topology.nodes
}

class SimConfigRequest(BaseModel):
    mode: str = "ma2c_reroute"

@app.get("/")
def get_index():
    return FileResponse(os.path.join(static_dir, "index.html"))

@app.get("/api/topology")
def get_topology():
    return sim_engine.topology.get_network_state_dict()

@app.post("/api/sim/reset")
def reset_simulation(req: Optional[SimConfigRequest] = None):
    mode = req.mode if req else "ma2c_reroute"
    sim_engine.reset(new_mode=mode)
    for agent in ia2c_agents.values():
        agent.reset_hidden()
    for agent in ma2c_agents.values():
        agent.reset_hidden()
    return {"status": "success", "mode": sim_engine.mode}

@app.get("/api/sim/step")
def step_simulation(steps: int = Query(default=1, ge=1, le=50)):
    """
    Advances simulation by `steps` seconds, querying active MARL agents.
    """
    latest_state = {}
    for _ in range(steps):
        agent_actions = {}
        # Get actions if in MARL mode
        if "ma2c" in sim_engine.mode:
            # Query MA2C agents with neighbor communication
            for nid, agent in ma2c_agents.items():
                incoming = sim_engine.topology.get_incoming_edges(nid)
                wave = [len(e.current_vehicles) for e in incoming[:4]]
                while len(wave) < 4: wave.append(0)
                wait = [e.waiting_time for e in incoming[:4]]
                while len(wait) < 4: wait.append(0.0)

                # Collect neighbor fingerprints
                nbr_fps = []
                for nbr_id in agent.neighbors:
                    nbr_agent = ma2c_agents[nbr_id]
                    nbr_fps.extend(nbr_agent.prev_policy)
                # Pad to expected size
                while len(nbr_fps) < agent.num_neighbors * 4:
                    nbr_fps.append(0.25)

                action, _ = agent.select_action(
                    wave=wave,
                    wait=wait,
                    neighbor_fingerprints=nbr_fps,
                    evaluate=True
                )
                agent_actions[nid] = action

        elif "ia2c" in sim_engine.mode:
            # Query IA2C agents independently
            for nid, agent in ia2c_agents.items():
                incoming = sim_engine.topology.get_incoming_edges(nid)
                wave = [len(e.current_vehicles) for e in incoming[:4]]
                while len(wave) < 4: wave.append(0)
                wait = [e.waiting_time for e in incoming[:4]]
                while len(wait) < 4: wait.append(0.0)

                action, _ = agent.select_action(
                    wave=wave,
                    wait=wait,
                    evaluate=True
                )
                agent_actions[nid] = action

        latest_state = sim_engine.step(agent_actions=agent_actions)

    return latest_state

@app.get("/api/paper_metrics")
def get_paper_metrics():
    """
    Returns the comprehensive dataset replicating Figures 3, 4, 5, 6, 7 from Sensors 2023, 23, 2373.
    """
    data = benchmark_service.generate_evaluation_dataset()
    return JSONResponse(content=data)

if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8001, reload=False)
