from agents.OrchestratorAgent.graph import orchestrator_agent
from agents.OrchestratorAgent.schema import OrchestratorState

state = OrchestratorState()
state.user_query = input("There is one duplicates_deleted.csv file in the sandbox/input just make sure to clean the file and save it in output folder")

result = orchestrator_agent.invoke(state.model_dump(), config={"recursion_limit": 100})

print("\n================ REPORT ================")
print(result["final_report"])