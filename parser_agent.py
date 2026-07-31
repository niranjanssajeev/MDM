import os
import json
from typing import List
from pydantic import BaseModel, Field
from crewai import Agent, Task, Crew, Process, LLM

# ==========================================
# 0. Configure Gemini 1.5 Flash via CrewAI LLM
# ==========================================
gemini_llm = LLM(
    model="gemini/gemini-1.5-flash",
    temperature=0.1,
    api_key=""
)

# ==========================================
# 1. Pydantic Schemas for Text Parsing
# ==========================================
class ParsedStep(BaseModel):
    step_number: str = Field(description="The step ID, e.g., '10-20'")
    raw_title: str = Field(description="The original step title")
    action: str = Field(description="The main verb, e.g., 'Remove', 'Detach'")
    target_assembly: str = Field(description="The main assembly being worked on")
    target_components: List[str] = Field(description="Specific parts being handled")
    fasteners_hardware: List[str] = Field(description="Hardware like 'M6 bolts', 'circlips', 'screws'")
    spatial_cues: str = Field(description="Directional words like 'front', 'rear', 'drive-end'")

class ParsedStepsList(BaseModel):
    parsed_steps: List[ParsedStep]

# ==========================================
# 2. Agent & Task
# ==========================================
def parse_service_steps(json_file_path: str):
    with open(json_file_path, 'r', encoding='utf-8') as f:
        raw_data = f.read()

    parser_agent = Agent(
        role="Technical Service Manual Parser",
        goal="Extract mechanical components, actions, and spatial cues from raw service steps.",
        backstory="You are an expert mechanical engineer and technical writer. You process unstructured service steps into clean metadata.",
        llm=gemini_llm,
        verbose=True,
        allow_delegation=False
    )

    parsing_task = Task(
        description=f"Analyze these gearbox service steps:\n\n{raw_data}\n\nExtract the mechanical entities and classify them strictly into the requested schema.",
        expected_output="A structured JSON list of parsed service steps.",
        agent=parser_agent,
        output_pydantic=ParsedStepsList
    )

    crew = Crew(
        agents=[parser_agent],
        tasks=[parsing_task],
        process=Process.sequential
    )

    result = crew.kickoff()
    return result.pydantic

if __name__ == "__main__":
    print("Initiating Text Parser Agent...")
    # Point this strictly to your new gearbox steps
    parsed_data = parse_service_steps("service_steps.json")
    
    output_filename = "parsed_steps_structured.json"
    with open(output_filename, "w", encoding="utf-8") as f:
        f.write(parsed_data.model_dump_json(indent=2))

    print(f"\n[+] Successfully parsed service steps and saved to '{output_filename}'\n")