import os,sys

from langgraph.graph import StateGraph, START, END

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from agents.OrchestratorAgent.schema import OrchestratorState
from agents.OrchestratorAgent.nodes import (decide_next, extractor, transformer,loader,
                                       sql_analyst, route_next, build_final_report)

g = StateGraph(OrchestratorState)

g.add_node("decide_next", decide_next)                  # LLM
g.add_node("extractor", extractor)
g.add_node("transformer", transformer)
g.add_node("loader", loader)
g.add_node("sql_analyst", sql_analyst)
g.add_node("build_final_report", build_final_report)

g.add_edge(START, "decide_next")
g.add_conditional_edges("decide_next", route_next,
                        {"extractor": "extractor",
                         "transformer": "transformer",
                         "loader": "loader",
                         "sql_analyst": "sql_analyst",
                         "build_final_report": "build_final_report"})

# every agent node goes back to the decider
g.add_edge("extractor", "decide_next")
g.add_edge("transformer", "decide_next")
g.add_edge("loader", "decide_next")
g.add_edge("sql_analyst", "decide_next")

g.add_edge("build_final_report", END)

orchestrator_agent = g.compile()



if __name__ == "__main__":
    
    from IPython.display import display, Image
    img = Image(orchestrator_agent.get_graph().draw_mermaid_png())
    with open("Images/Orchestrator_Agent_Graph.png", "wb") as f:
        f.write(img.data)

    # state=OrchestratorState()
    # state.user_query="Which are the tables currently present in the database can you tell me "
    # response=orchestrator_agent.invoke(state)

    # import json
    # with open("./test.json","w",encoding="utf-8") as file:
    #     json.dump(dict(response),file,indent=2,ensure_ascii=False, default=str)