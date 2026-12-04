import os, re, sys, time, socket, ipaddress
from urllib.parse import urlparse
import pandas as pd
import requests

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from utils.llm import get_LLM
from agents.Extracting_Agent.config import EXTRACTED_DIR, REQUEST_TIMEOUT, MAX_ATTEMPTS
from agents.Extracting_Agent.schema import ExtractAgentState, UrlSchema, ExtractedUrlsSchema

# DataFrames live here, NOT in the state
DFS = {}


def safe_invoke(chain, prompt):
    """Returns the parsed object, or None if the LLM returned empty text / invalid JSON."""
    try:
        return chain.invoke(prompt)
    except Exception as e:
        print(f"[structured output failed] {type(e).__name__}: {str(e)[:120]}")
        return None

# ------------------------------------------------------------------
# 1. Extract links (LLM): structured output returns list[UrlSchema]
#    The LLM repairs typos AND picks a file name for each link
# ------------------------------------------------------------------
def extract_links(state: ExtractAgentState):
    llm = get_LLM("medium")

    prompt = f"""You extract API links from a user request and name the file each one will be saved as.

            Rules for "url":
            - Return every link the user wants to fetch data from.
            - Fix obvious typos in the scheme: "htp://", "htps://", "https//", "https:/" become "https://".
            If a link has no scheme (for example "api.example.com/users"), add "https://".
            - Copy the host, path and query string EXACTLY. Never invent, shorten or change them.
            - Remove trailing punctuation that is not part of the link (".", ",", ")").
            - Do not include duplicates.

            Rules for "name":
            - A short snake_case name that describes the data, e.g. "github_users", "weather_pune", "covid_stats".
            - Use the name the user gave if they named the file; otherwise infer it from the link and the request.
            - Letters, digits and underscores only. No extension, no spaces, no slashes. Maximum 40 characters.
            - Every name must be different.

            Leave attempts, error and done at their defaults.

            Output format: a JSON object {{"urls": [{{"url": "https://...", "name": "..."}}]}}.
            If there are no links return {{"urls": []}}. Never return an empty reply.

            User request:
    {state.user_query}"""

    result = safe_invoke(llm.with_structured_output(ExtractedUrlsSchema), prompt)
    raw = result.urls if result else []

    # rebuild each entry: validate the url, clean the name, drop anything else the LLM filled in
    urls_list, seen_urls, seen_names = [], set(), set()
    for i, item in enumerate(raw, start=1):
        url = item.url.strip()
        p = urlparse(url)
        if p.scheme not in ("http", "https") or not p.netloc or url in seen_urls:
            continue

        name = re.sub(r"\W+", "_", item.name.strip().lower()).strip("_")[:40] or f"api_{i}"
        base, n = name, 2
        while name in seen_names:                    # guarantee unique file names
            name = f"{base}_{n}"
            n += 1

        seen_urls.add(url)
        seen_names.add(name)
        urls_list.append(UrlSchema(url=url, name=name))

    state.urls_list = urls_list
    state.urls_cnt = -1
    state.messages = [f"Links found: {[(u.name, u.url) for u in urls_list]}"]
    print(state.messages[-1])
    return state

# ------------------------------------------------------------------
# 2. Select url: move to the next link
# ------------------------------------------------------------------
def select_url(state: ExtractAgentState):
    state.urls_cnt += 1
    state.current_url = state.urls_list[state.urls_cnt].url
    state.messages = [f"--- Link {state.urls_cnt + 1}/{len(state.urls_list)}: {state.current_url} ---"]
    print(f"Current selected link: {state.current_url}, [{state.urls_cnt+1}/{len(state.urls_list)}]")
    return state


# ------------------------------------------------------------------
# 3. Check secure: https only, and the host must be a public address
#    (blocks localhost, 10.x, 192.168.x, 169.254.x and similar)
# ------------------------------------------------------------------
def check_secure(state: ExtractAgentState):
    u = state.urls_list[state.urls_cnt]
    p = urlparse(u.url)
    try:
        if p.scheme != "https":
            raise ValueError("not https, the connection would be unencrypted")
        for info in socket.getaddrinfo(p.hostname, p.port or 443):
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                raise ValueError(f"host points to a non-public address ({ip})")
    except Exception as e:
        u.error = f"Insecure link: {e}"
        state.messages = [f"[!] {u.url} rejected: {u.error}"]
        print(state.messages[-1])
        return state

    state.messages = ["Link is secure (https, public host)"]
    return state


# ------------------------------------------------------------------
# 4. Fetch to dataframe: call the API, JSON -> DataFrame
#    Each call counts as an attempt; this node is re-entered on failure
# ------------------------------------------------------------------
def fetch_to_dataframe(state: ExtractAgentState):
    u = state.urls_list[state.urls_cnt]
    u.attempts += 1
    print(f"Calling the API . . . (attempt {u.attempts}/{MAX_ATTEMPTS})")
    try:
        r = requests.get(u.url, timeout=REQUEST_TIMEOUT)
        r.raise_for_status()
        data = r.json()

        # a dict usually wraps the list: {"results": [...]}, so take the first list inside it
        if isinstance(data, dict):
            data = next((v for v in data.values() if isinstance(v, list)), [data])

        df = pd.json_normalize(data)                     # flattens nested dicts into columns
        if df.empty:
            raise ValueError("no records in the response")
    except Exception as e:
        u.error = f"{type(e).__name__}: {str(e)[:100]}"
        state.messages = [f"[!] attempt {u.attempts}/{MAX_ATTEMPTS} failed: {u.error}"]
        print(state.messages[-1])
        time.sleep(2 * u.attempts)                       # short wait before the retry
        return state

    DFS[u.url] = df
    u.done = True
    u.error = ""
    state.messages = [f"Converted to DataFrame: {len(df)} rows, {df.shape[1]} cols (attempt {u.attempts})"]
    return state


# ------------------------------------------------------------------
# 5. Save CSV: write to sandbox/extracted using the LLM-chosen name, then FREE the memory
# ------------------------------------------------------------------
def save_csv(state: ExtractAgentState):
    u = state.urls_list[state.urls_cnt]
    df = DFS.pop(u.url)

    os.makedirs(EXTRACTED_DIR, exist_ok=True)
    out = os.path.join(EXTRACTED_DIR, f"{u.name}.csv")
    df.to_csv(out, index=False)

    state.messages = [f"[saved] {u.name}: {len(df)} rows, {df.shape[1]} cols -> {out}"]
    print(state.messages[-1])
    return state

# ------------------------------------------------------------------
# 6. report
# ------------------------------------------------------------------
def build_report(state: ExtractAgentState):
    ok = sum(u.done for u in state.urls_list)
    lines = [f"Extraction finished: {ok}/{len(state.urls_list)} succeeded"]
    for u in state.urls_list:
        lines.append(f"  [{'done' if u.done else 'failed'}] {u.url}" +
                     (f" ({u.attempts} attempt(s))" if u.done else f": {u.error}"))
    state.report = "\n".join(lines)
    DFS.clear()
    return state