import os,sys
from langgraph.graph import StateGraph, START, END

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from agents.LoaderAgent.schema import LoaderAgentState
from agents.LoaderAgent.nodes import (plan_load, scan_cleaned, select_file, create_table, insert_rows,
                                 release_file, build_report,
                                 after_scan, after_create, after_insert, has_next_file)

g = StateGraph(LoaderAgentState)

g.add_node("plan_load", plan_load)                      # LLM
g.add_node("scan_cleaned", scan_cleaned)
g.add_node("select_file", select_file)
g.add_node("create_table", create_table)
g.add_node("insert_rows", insert_rows)
g.add_node("release_file", release_file)
g.add_node("build_report", build_report)

g.add_edge(START, "plan_load")
g.add_edge("plan_load", "scan_cleaned")
g.add_conditional_edges("scan_cleaned", after_scan,
                        {"select_file": "select_file", "build_report": "build_report"})
g.add_edge("select_file", "create_table")
g.add_conditional_edges("create_table", after_create,
                        {"insert_rows": "insert_rows", "create_table": "create_table",
                         "release_file": "release_file"})
g.add_conditional_edges("insert_rows", after_insert,
                        {"create_table": "create_table", "release_file": "release_file"})
g.add_conditional_edges("release_file", has_next_file,
                        {"select_file": "select_file", "build_report": "build_report"})
g.add_edge("build_report", END)

loader_agent = g.compile()


if __name__ == "__main__":
    from IPython.display import display, Image
    img = Image(loader_agent.get_graph().draw_mermaid_png())
    with open("Images/Loader_Agent_Graph.png", "wb") as f:
        f.write(img.data)

    # s = LoaderAgentState()
    # s.user_query = input("What should be loaded? ") or "Load all cleaned files"
    # result = load_app.invoke(s.model_dump(), config={"recursion_limit": 100})
    # print("\n================ REPORT ================")
    # print(result["report"])