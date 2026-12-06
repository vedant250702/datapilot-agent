import sys,os
from langgraph.graph import StateGraph, START, END

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from agents.ExtractionAgent.schema import ExtractAgentState
from agents.ExtractionAgent.nodes import (extract_links, select_url, check_secure, fetch_to_dataframe,
                                            save_csv, build_report)
from agents.ExtractionAgent.config import MAX_ATTEMPTS


#---------------- ROUTINGS -----------------#
def has_next_url(state: ExtractAgentState):
    return "select_url" if state.urls_cnt + 1 < len(state.urls_list) else "build_report"

def after_extract(state: ExtractAgentState):
    return "select_url" if state.urls_list else "build_report"

def after_secure(state: ExtractAgentState):
    u = state.urls_list[state.urls_cnt]
    return has_next_url(state) if u.error else "fetch_to_dataframe"      # insecure -> skip the link

def after_fetch(state: ExtractAgentState):
    u = state.urls_list[state.urls_cnt]
    if u.done:
        return "save_csv"
    if u.attempts < MAX_ATTEMPTS:
        return "fetch_to_dataframe"                                      # try again
    return has_next_url(state)                                           # max attempts reached -> next link

g = StateGraph(ExtractAgentState)

g.add_node("extract_links", extract_links)                  
g.add_node("select_url", select_url)
g.add_node("check_secure", check_secure)
g.add_node("fetch_to_dataframe", fetch_to_dataframe)
g.add_node("save_csv", save_csv)
g.add_node("build_report", build_report)

g.add_edge(START, "extract_links")
g.add_conditional_edges("extract_links", after_extract,
                            {"select_url": "select_url", "build_report": "build_report"})
g.add_edge("select_url", "check_secure")
g.add_conditional_edges("check_secure", after_secure,
                            {"fetch_to_dataframe": "fetch_to_dataframe", "select_url": "select_url",
                             "build_report": "build_report"})
g.add_conditional_edges("fetch_to_dataframe", after_fetch,
                            {"save_csv": "save_csv", "fetch_to_dataframe": "fetch_to_dataframe",
                             "select_url": "select_url", "build_report": "build_report"})
g.add_conditional_edges("save_csv", has_next_url,
                            {"select_url": "select_url", "build_report": "build_report"})
g.add_edge("build_report", END)

 


ExtractAgent = g.compile()


if __name__ == "__main__":
    
    from IPython.display import display, Image
    img = Image(ExtractAgent.get_graph().draw_mermaid_png())
    with open("Images/Extract_Agent_Graph.png", "wb") as f:
        f.write(img.data)
    state = ExtractAgentState()
    state.user_query = "I want to extract the data from the API endpoint 'https://pokeapi.co/api/v2/pokemon' and save it to data/extract folder in the csv folder"
    state_dict = state.model_dump()

    result = ExtractAgent.invoke(state_dict, config={"recursion_limit": 100})

    print("\n================ REPORT ================")
    print(result["report"])