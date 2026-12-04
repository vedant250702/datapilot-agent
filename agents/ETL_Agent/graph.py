import os,sys
from langgraph.graph import StateGraph,START, END


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__),"..","..")))
from agents.ETL_Agent.config import MAX_ATTEMPTS
from agents.ETL_Agent.schema import ETLAgentState
from agents.ETL_Agent.nodes import (curate_query, scan_directory, store_file_names, select_file, schema_details,
                   analyze, select_query, generate_query,execute_query)
from agents.ETL_Agent.guardrail import check_safety

graph_builder=StateGraph(ETLAgentState)

# ------------------------------------------------------------------
# Routers (they replace the "check index" boxes in your diagram)
# ------------------------------------------------------------------
def file_index(state):
    """Check file index: is there another file after the current one?"""
    # the index points at the file just finished, so a next file exists while idx < len - 1
    return "select_file" if state.files_cnt < len(state.files_list) - 1 else END


def query_index(state):
    """Check query index: more queries, analyze again, or finish the file."""
    if state.queries_perform_cnt < len(state.queries_list) - 1:
        return "select_query"          # more queries in the list
    if state.analysis_cnt < MAX_ATTEMPTS:
        return "schema_details"        # re-profile the modified df and analyze again
    return file_index(state)           # analysis limit reached: finish this file


def after_analyze(state):
    """After analyze: run the new queries, or finish the file if there are none."""
    if state.queries_perform_cnt < len(state.queries_list) - 1:
        return "select_query"          # analysis appended new queries
    return file_index(state)           # nothing new: this file is finished


def after_safety(state):
    """After check_safety: execute, retry generation, or give up on this query."""
    if state.guard_ok:
        return "execute_query"
    q = state.queries_list[state.queries_perform_cnt]
    # on give-up the query stays done=False and we move on
    return "generate_query" if q.attempts < MAX_ATTEMPTS else query_index(state)


def after_execute(state):
    """After execute_query: move on if it worked or attempts are used up, else retry."""
    q = state.queries_list[state.queries_perform_cnt]
    if state.guard_ok or q.attempts >= MAX_ATTEMPTS:
        return query_index(state)      # success, or given up (done stays False)
    return "generate_query"            # retry, the error is fed back to the LLM


# ------------------------------------------------------------------
# Nodes (node name = function name)
# ------------------------------------------------------------------
for node in (curate_query, scan_directory, store_file_names, select_file, schema_details,
             analyze, select_query, generate_query, check_safety, execute_query):
    graph_builder.add_node(node.__name__, node)

# ------------------------------------------------------------------
# Edges (same order as your diagram)
# The destination lists in the conditional edges are only for drawing the graph
# correctly; they list every node the router can return.
# ------------------------------------------------------------------
graph_builder.add_edge(START, "curate_query")
graph_builder.add_edge("curate_query", "scan_directory")
graph_builder.add_edge("scan_directory", "store_file_names")
graph_builder.add_conditional_edges("store_file_names", file_index,
    ["select_file", END])                                           # no files selected -> END

graph_builder.add_edge("select_file", "schema_details")
graph_builder.add_edge("schema_details", "analyze")
graph_builder.add_conditional_edges("analyze", after_analyze,
    ["select_query", "select_file", END])

graph_builder.add_edge("select_query", "generate_query")
graph_builder.add_edge("generate_query", "check_safety")
graph_builder.add_conditional_edges("check_safety", after_safety,
    ["execute_query", "generate_query", "select_query", "schema_details", "select_file", END])
graph_builder.add_conditional_edges("execute_query", after_execute,
    ["generate_query", "select_query", "schema_details", "select_file", END])

ETL_Agent = graph_builder.compile()




if __name__ == "__main__":
    # result = ETL_Agent.invoke(
    #     {"user_query": input("What should the ETL agent do?\n> ")},
    #     config={"recursion_limit": 500},   # high limit: files x queries x retries x analysis rounds
    # )
    from IPython.display import display, Image
    img = Image(ETL_Agent.get_graph().draw_mermaid_png())
    with open("ETL_Agent_graph.png", "wb") as f:
        f.write(img.data)
    # print("\n".join(result["messages"]))

    state = ETLAgentState()                         # build the state with its defaults
    state.user_query = "Do the ETL on the duplicates deleted file which is present in the sandbox/input? Perform only two queries \n> "   # input goes into the state

    result = ETL_Agent.invoke(
        state.model_dump(),                         # state -> dict
        config={"recursion_limit": 500},
    )

    import json
    with open("./test.json","w",encoding="utf-8") as file:
        json.dump(dict(result),file,indent=2,ensure_ascii=False, default=str)