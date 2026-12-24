# Multi-Agent Reinforcement Learning for Traffic Flow Management of Autonomous Vehicles

Implementation of the research paper published in **Sensors 2023, 23, 2373 (MDPI)**:  
*Anum Mushtaq, Irfan Ul Haq, Muhammad Azeem Sarwar, Asifullah Khan, Wajeeha Khalil, and Muhammad Abid Mughal.*  
DOI: [10.3390/s23052373](https://doi.org/10.3390/s23052373)

---

## 📌 Project Overview
This project presents an end-to-end framework combining **Multi-Agent Reinforcement Learning (MARL)** and **Dynamic Rerouting** to optimize traffic signal timings and alleviate congestion across a **7-intersection road network** handling 7,200 autonomous vehicles.

### 🏆 Key Benchmark Results (Table 1 & Figure 7)
| Control Method | Average Travel Time | Improvement vs Baseline |
| :--- | :---: | :---: |
| **Without MARL & Rerouting (Pre-timed Signals)** | **13,076 s** | Baseline |
| **IA2C (Without Rerouting)** | 11,375 s | 13.0% |
| **IA2C + Dijkstra Dynamic Rerouting** | 10,152 s | 17.0% |
| **MA2C (Without Rerouting)** | 9,564 s | 26.8% |
| **MA2C + Dijkstra Dynamic Rerouting (Proposed)** | **8,036 s** | **38.5% Reduction** |

---

## 🧠 System Architecture & Methodology

### 1. 7-Layer Spatiotemporal A-RNN (Artificial Recurrent Neural Network)
* **Input Layer:** Collects `wave` (queue lengths per lane), `wait` (average delay per lane), and `neighboring policies` (for MA2C).
* **Fully Connected Layers:** `FC_wave` (128 units), `FC_wait` (32 units), `FC_neighbor` (64 units).
* **Convolutional Layers:** 2 &times; Conv1D layers aggregating spatiotemporal incoming lane features.
* **Recurrent Layers:** 2 &times; LSTM layers (hidden size 64) capturing temporal vehicle progression history.
* **Actor & Critic Heads:** 
  - Actor Head: 32 hidden units with ReLU &rarr; Softmax over traffic signal phases.
  - Critic Head: 32 hidden units with ReLU &rarr; Scalar state-value evaluation $V(h_t)$.
* **Optimizer & Hyperparameters:** RMSprop ($\alpha=0.99, \text{lr}=0.01$), $\gamma = 0.99$, Replay Buffer = 10,000, Batch Size = 100.

### 2. Multi-Agent Reinforcement Learning (MARL)
* **Independent Advantage Actor-Critic (IA2C - Algorithm 1):** Each intersection agent independently optimizes its local policy with entropy regularization parameter $\beta$.
* **Multi-Agent Advantage Actor-Critic (MA2C - Algorithm 2):** Centralized Training with Decentralized Execution (CTDE). Agents exchange policy fingerprints $\pi_{t-1, \mathcal{N}_a}$ and receive spatially discounted rewards from adjacent intersections.

### 3. Dynamic Rerouting Engine (Algorithm 3)
* Uses Dijkstra's algorithm to precalculate the shortest path $S_p$ and alternate paths $[A_{p1}, A_{p2}, \dots]$.
* Continuously evaluates road density $d$:
  - When $d \ge d_c$ (critical density = 0.45), updates estimated travel time $U_t = W_t + X_t$.
  - When $d \ge d_j$ (jam density = 0.75) and $U_{t, S_p} > A_{p1}$, vehicles approaching intersections are dynamically rerouted to the least congested alternate corridor.

---

## 📂 Project Structure
```
Autonomous_Traffic_Flow_Management/
├── config.py                 # Simulation & Training parameters (Table 1 & 2)
├── network_topology.py       # 7-Intersection road topology & graph model
├── dijkstra_rerouter.py      # Algorithm 3 (Dynamic Dijkstra Rerouting)
├── models.py                 # 7-Layer A-RNN PyTorch architecture
├── ia2c_agent.py             # Algorithm 1: IA2C Agent implementation
├── ma2c_agent.py             # Algorithm 2: MA2C Agent implementation
├── traffic_simulator.py      # High-fidelity microscopic simulation engine
├── training_evaluation.py    # Generates experimental evaluation curves (Figs 3-7)
├── sumo_generator.py         # Generates SUMO .net.xml and .rou.xml files
├── app.py                    # FastAPI server & REST API
├── requirements.txt          # Python dependencies
├── run.bat                   # 1-Click execution script
├── research_paper.pdf        # MDPI Sensors 2023 published paper
└── static/
    └── index.html            # Web dashboard, canvas heatmap & Chart.js plots
```

---

## 🚀 How to Run

1. Simply double-click **`run.bat`** (or execute from terminal):
```powershell
pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8001
```

2. Open your web browser to:
```
http://localhost:8001
```

3. Explore the dashboard:
* **🚦 Live Network Simulator:** Watch vehicles navigate the 7 intersections, observe dynamic signal toggling, and see live congestion heatmaps matching Figure 8. Switch modes in real time to compare Pre-timed, IA2C, and MA2C with Dijkstra rerouting.
* **📊 Benchmark & Plots:** Interactive Chart.js graphs replicating Figures 3, 4, 5, 6, and 7 from the paper.
* **🧠 Architecture & Specs:** Detailed inspection of the 7-layer A-RNN network and algorithmic formulations.
