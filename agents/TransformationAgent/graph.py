import os, sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from langgraph.graph import StateGraph, START, END

from agents.TransformationAgent.schema import TransformingAgentState
from agents.TransformationAgent.nodes import (
    curate_query, scan_directory, store_file_names, select_file, schema_details,
    clean_text, fix_dtypes, normalize_categories, fix_invalid_values, remove_duplicates,
    handle_missing, drop_constant_columns, save_file, build_report
)

# ------------------------------------------------------------------
# 14. Router + report
# ------------------------------------------------------------------
def has_next_file(state: TransformingAgentState):
    return "select_file" if state.files_cnt + 1 < len(state.files_list) else "build_report"

def after_store_file_names(state: TransformingAgentState):
    return "select_file" if state.files_list else "build_report"




g = StateGraph(TransformingAgentState)

    # ---- nodes ----
g.add_node("curate_query", curate_query)                    # LLM
g.add_node("scan_directory", scan_directory)
g.add_node("store_file_names", store_file_names)            # LLM
g.add_node("select_file", select_file)
g.add_node("schema_details", schema_details)
g.add_node("clean_text", clean_text)
g.add_node("fix_dtypes", fix_dtypes)
g.add_node("normalize_categories", normalize_categories)
g.add_node("fix_invalid_values", fix_invalid_values)
g.add_node("remove_duplicates", remove_duplicates)
g.add_node("handle_missing", handle_missing)
g.add_node("drop_constant_columns", drop_constant_columns)
g.add_node("save_file", save_file)
g.add_node("build_report", build_report)

# ---- setup edges ----
g.add_edge(START, "curate_query")
g.add_edge("curate_query", "scan_directory")
g.add_edge("scan_directory", "store_file_names")

# nothing selected -> skip straight to the report
g.add_conditional_edges("store_file_names", after_store_file_names,
                            {"select_file": "select_file", "build_report": "build_report"})

# ---- per-file cleaning pipeline (fixed order) ----
g.add_edge("select_file", "schema_details")
g.add_edge("schema_details", "clean_text")
g.add_edge("clean_text", "fix_dtypes")
g.add_edge("fix_dtypes", "normalize_categories")
g.add_edge("normalize_categories", "fix_invalid_values")
g.add_edge("fix_invalid_values", "remove_duplicates")
g.add_edge("remove_duplicates", "handle_missing")
g.add_edge("handle_missing", "drop_constant_columns")
g.add_edge("drop_constant_columns", "save_file")

    # ---- loop over files, then finish ----
g.add_conditional_edges("save_file", has_next_file,
                            {"select_file": "select_file", "build_report": "build_report"})
g.add_edge("build_report", END)




TransformationAgent = g.compile()


# ------------------------------------------------------------------
# Run
# ------------------------------------------------------------------
if __name__ == "__main__":

    from IPython.display import display, Image
    img = Image(TransformationAgent.get_graph().draw_mermaid_png())
    with open("Images/Transforming_Agent_Graph.png", "wb") as f:
        f.write(img.data)


    state = TransformingAgentState()

    # 2. fill the query in it
    state.user_query = "There is one duplicates_deleted.csv file in the sandbox/input just make sure to clean the file and save it in output folder"

    # 3. convert the state to a dict
    state_dict = state.model_dump()

    # 4. invoke the agent
    result = TransformationAgent.invoke(state_dict, config={"recursion_limit": 100})

    print("\n================ REPORT ================")
    print(result["report"])
    # optional: print the graph as a mermaid diagram
    # print(app.get_graph().draw_mermaid())