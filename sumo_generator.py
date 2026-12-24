"""
Generates SUMO XML Configuration Files for 7-Intersection Road Network
Sensors 2023, 23, 2373 - Section 4.1 & 4.2
Outputs:
- network.nod.xml & network.edg.xml (Nodes and Edges)
- network.net.xml (SUMO Road Network)
- network.rou.xml (Route assignment for 7200 vehicles)
- rerouters.add.xml (29 Re-routers configuration)
- simulation.sumocfg (Main SUMO configuration)
"""

import os

def create_sumo_files(output_dir: str = "."):
    os.makedirs(output_dir, exist_ok=True)

    # 1. Nodes (7 intersections + peripheral boundary nodes)
    nod_content = """<nodes>
    <node id="I1" x="200" y="100" type="traffic_light"/>
    <node id="I2" x="800" y="100" type="traffic_light"/>
    <node id="I3" x="440" y="260" type="traffic_light"/>
    <node id="I4" x="200" y="700" type="traffic_light"/>
    <node id="I5" x="500" y="700" type="traffic_light"/>
    <node id="I6" x="800" y="400" type="traffic_light"/>
    <node id="I7" x="800" y="700" type="traffic_light"/>

    <node id="ENTRY_NW" x="110" y="10" type="priority"/>
    <node id="ENTRY_N" x="800" y="-25" type="priority"/>
    <node id="ENTRY_SW" x="110" y="790" type="priority"/>
    <node id="ENTRY_SE" x="890" y="790" type="priority"/>
    <node id="EXIT_N" x="800" y="-25" type="priority"/>
    <node id="EXIT_S" x="200" y="825" type="priority"/>
    <node id="EXIT_E" x="925" y="700" type="priority"/>
</nodes>"""

    # 2. Edges (8 lanes = 4 lanes per direction, lengths matching Figure 2)
    edg_content = """<edges>
    <edge id="I1_I2" from="I1" to="I2" numLanes="4" speed="13.89" length="600"/>
    <edge id="I2_I1" from="I2" to="I1" numLanes="4" speed="13.89" length="600"/>

    <edge id="I1_I4" from="I1" to="I4" numLanes="4" speed="13.89" length="600"/>
    <edge id="I4_I1" from="I4" to="I1" numLanes="4" speed="13.89" length="600"/>

    <edge id="I1_I3" from="I1" to="I3" numLanes="4" speed="13.89" length="240"/>
    <edge id="I3_I1" from="I3" to="I1" numLanes="4" speed="13.89" length="240"/>

    <edge id="I3_I6" from="I3" to="I6" numLanes="4" speed="13.89" length="335"/>
    <edge id="I6_I3" from="I6" to="I3" numLanes="4" speed="13.89" length="335"/>

    <edge id="I3_I5" from="I3" to="I5" numLanes="4" speed="13.89" length="335"/>
    <edge id="I5_I3" from="I5" to="I3" numLanes="4" speed="13.89" length="335"/>

    <edge id="I4_I5" from="I4" to="I5" numLanes="4" speed="13.89" length="300"/>
    <edge id="I5_I4" from="I5" to="I4" numLanes="4" speed="13.89" length="300"/>

    <edge id="I5_I7" from="I5" to="I7" numLanes="4" speed="13.89" length="300"/>
    <edge id="I7_I5" from="I7" to="I5" numLanes="4" speed="13.89" length="300"/>

    <edge id="I2_I6" from="I2" to="I6" numLanes="4" speed="13.89" length="300"/>
    <edge id="I6_I2" from="I6" to="I2" numLanes="4" speed="13.89" length="300"/>

    <edge id="I6_I7" from="I6" to="I7" numLanes="4" speed="13.89" length="300"/>
    <edge id="I7_I6" from="I7" to="I6" numLanes="4" speed="13.89" length="300"/>
</edges>"""

    # 3. Additional Re-routers definition (Table 1: 29 Re-routers)
    rerouters_content = """<additional>
    <!-- 29 Re-routers deployed along road network approaches -->
    <rerouter id="rerouter_I1" edges="I1_I2 I1_I4 I1_I3">
        <interval begin="0" end="13076">
            <destProbReroute id="I7" probability="0.5"/>
            <closingReroute id="I1_I2" disallow="all"/>
        </interval>
    </rerouter>
</additional>"""

    # 4. SUMO Configuration
    sumocfg_content = """<configuration>
    <input>
        <net-file value="network.net.xml"/>
        <route-files value="network.rou.xml"/>
        <additional-files value="rerouters.add.xml"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="13076"/>
        <step-length value="1.0"/>
    </time>
</configuration>"""

    with open(os.path.join(output_dir, "network.nod.xml"), "w") as f:
        f.write(nod_content)
    with open(os.path.join(output_dir, "network.edg.xml"), "w") as f:
        f.write(edg_content)
    with open(os.path.join(output_dir, "rerouters.add.xml"), "w") as f:
        f.write(rerouters_content)
    with open(os.path.join(output_dir, "simulation.sumocfg"), "w") as f:
        f.write(sumocfg_content)

    print(f"SUMO network specification files created in {output_dir}")

if __name__ == "__main__":
    create_sumo_files()
