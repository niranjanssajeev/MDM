import os
import json
import trimesh
import numpy as np
from typing import List
from pydantic import BaseModel, Field
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import BaseTool

# ==========================================
# 0. Configure Gemini LLM
# Use the stable gemini-1.5-flash to avoid 429 quotas.
# The 'gemini/' prefix tells LiteLLM to route to Google.
# ==========================================
gemini_llm = LLM(
    model="gemini/gemini-1.5-flash", 
    api_key=os.environ.get(""),
    temperature=0.1 # Lowered temperature for stricter JSON output
)
# ==========================================
# 1. Custom Tools for Semantic Geometry Extraction
# ==========================================
class SemanticGLBAnalyzerTool(BaseTool):
    name: str = "Semantic GLB Analyzer"
    description: str = "Analyzes a chaotic GLB file and categorizes meshes by physical volume, spatial location, and size clusters."

    def _run(self, file_path: str) -> str:
        try:
            scene = trimesh.load(file_path, force='scene')
            meshes = []
            
            for node_name, node in scene.graph.nodes.items():
                if 'geometry' in node and node['geometry'] is not None:
                    mesh_name = node['geometry']
                    mesh = scene.geometry[mesh_name]
                    
                    meshes.append({
                        "id": mesh_name,
                        "volume": mesh.volume,
                        "center_y": mesh.centroid[1], 
                        "center_z": mesh.centroid[2]
                    })
            
            if not meshes:
                return "No geometry found."

            volumes = [m['volume'] for m in meshes]
            
            # Categorize into Tiny (Fasteners) and Large (Casings)
            tiny_threshold = np.percentile(volumes, 15)
            tiny_meshes = [m['id'] for m in meshes if m['volume'] <= tiny_threshold]
            
            large_threshold = np.percentile(volumes, 90)
            large_meshes = [m['id'] for m in meshes if m['volume'] >= large_threshold]
            
            report = (
                f"### 3D Spatial & Geometric Analysis Report ###\n"
                f"Total meshes analyzed: {len(meshes)}\n\n"
                f"1. TINY HARDWARE (Likely M6 bolts, screws, dowel pins, snap rings):\n"
                f"Mesh IDs: {tiny_meshes}\n\n"
                f"2. LARGE ASSEMBLIES (Likely housing halves, outer casing):\n"
                f"Mesh IDs: {large_meshes}\n\n"
                f"3. MEDIUM COMPONENTS (Likely shafts, bearings, gears, flanges):\n"
                f"Hint: Any mesh not in the Tiny or Large list falls here. Look for clusters of similar volumes."
            )
            return report
        except Exception as e:
            return f"Error extracting GLB data: {str(e)}"

# ==========================================
# 2. Pydantic Structured Output Schemas
# ==========================================
class StepMapping(BaseModel):
    step_number: str = Field(description="The service step ID (e.g., '10-20')")
    title: str = Field(description="The title of the service step")
    matched_meshes: List[str] = Field(description="List of exact Mesh IDs mapped to this step. Must not be empty.")

class FinalMappingOutput(BaseModel):
    mapping: List[StepMapping]

# ==========================================
# 3. Agent Definitions
# ==========================================
def build_geometry_agent() -> Agent:
    return Agent(
        role="3D Geometry Spatial Analyzer",
        goal="Extract and analyze spatial properties, bounding boxes, and mesh IDs from a raw GLB file.",
        backstory=(
            "You are an expert 3D graphics engineer. You analyze raw, chaotic GLTF/GLB files "
            "that lack proper naming conventions. You use specialized tools to extract bounding "
            "boxes and spatial coordinates to understand the physical scale and location of "
            "various meshes (like tiny screws vs. large base plates)."
        ),
        tools=[SemanticGLBAnalyzerTool()],
        llm=gemini_llm,
        verbose=True,
        allow_delegation=False
    )

def build_mapping_agent() -> Agent:
    return Agent(
        role="Service-to-3D Mapping Orchestrator",
        goal="Bridge structured textual service instructions with raw 3D spatial data to output a final mapping JSON.",
        backstory=(
            "You are the master orchestrator of an agentic pipeline. You possess advanced spatial reasoning. "
            "You take parsed semantic text and align them with geometric categories provided by the Analyzer. "
            "Tiny bounding boxes indicate screws/nuts, while large overlapping boxes indicate main assemblies. "
            "You MUST output precise Mesh IDs and NEVER leave the matched_meshes list empty."
        ),
        llm=gemini_llm,
        verbose=True,
        allow_delegation=False
    )

# ==========================================
# 4. Task Definitions & Pipeline
# ==========================================
def run_mapping_pipeline(parsed_text_path: str, glb_file_path: str):
    with open(parsed_text_path, "r", encoding="utf-8") as f:
        parsed_text_data = f.read()

    geometry_agent = build_geometry_agent()
    mapping_agent = build_mapping_agent()

    extract_geometry_task = Task(
        description=(
            f"Use the Semantic GLB Analyzer tool to analyze the file at '{glb_file_path}'. "
            "Identify the spatial layout, differentiating small hardware from large assemblies based on the volume percentiles."
        ),
        expected_output="A comprehensive spatial summary report of the 3D meshes.",
        agent=geometry_agent
    )

    final_mapping_task = Task(
        description=(
            f"Inputs:\n"
            f"1. Parsed gearbox service steps: {parsed_text_data}\n"
            f"2. Spatial geometry report from the Geometry Analyzer.\n\n"
            "You MUST map each service step to specific 3D Mesh IDs. DO NOT leave the matched_meshes list empty. "
            "Use these gearbox heuristics:\n"
            "- 'M6 bolts', 'dowel pins', 'cap screws', 'snap rings': Map to TINY HARDWARE meshes.\n"
            "- 'Housing halves', 'casing': Map to LARGE ASSEMBLIES meshes.\n"
            "- 'Bearings', 'gears', 'shafts', 'flanges': Map to MEDIUM components not listed in Tiny or Large.\n"
            "Make your best logical deduction and assign the corresponding 'Mesh_#' IDs."
        ),
        expected_output="A structured JSON file mapping each service step to its corresponding 3D mesh IDs.",
        agent=mapping_agent,
        output_pydantic=FinalMappingOutput
    )

    crew = Crew(
        agents=[geometry_agent, mapping_agent],
        tasks=[extract_geometry_task, final_mapping_task],
        process=Process.sequential
    )

    result = crew.kickoff()
    return result.pydantic

if __name__ == "__main__":
    print("Initiating Geometry & Mapping Swarm using Gemini 1.5 Flash...")
    
    # Run ONLY for the gearbox
    final_output = run_mapping_pipeline("parsed_steps_structured.json", "gearbox_service_unit.glb")
    
    output_filename = "final_gearbox_mapping.json"
    with open(output_filename, "w", encoding="utf-8") as f:
        f.write(final_output.model_dump_json(indent=2))

    print(f"\n[+] Pipeline complete. Target meshes successfully written to '{output_filename}'\n")