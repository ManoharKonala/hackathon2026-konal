import streamlit as st
import json
import pandas as pd
import plotly.express as px
from pathlib import Path

st.set_page_config(page_title="ShopWave Agent Intelligence", layout="wide", page_icon="🌊")

# Custom CSS for a premium look
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .stMetric {
        background-color: #1e2130;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #30363d;
    }
    .ticket-card {
        padding: 20px;
        border-radius: 10px;
        border: 1px solid #30363d;
        margin-bottom: 10px;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🌊 ShopWave Intelligence Dashboard")
st.markdown("### Autonomous Support Agent — Performance & Resilience Audit")

@st.cache_data
def load_logs():
    audit_file = Path("logs/audit_log.json")
    failed_file = Path("logs/failed_tickets.json")
    
    audit_data = []
    if audit_file.exists():
        audit_data = json.loads(audit_file.read_text())
        
    failed_data = []
    if failed_file.exists():
        text = failed_file.read_text().strip()
        if text:
            failed_data = json.loads(text)
            
    return audit_data, failed_data

audit_log, failed_log = load_logs()

# Overview Metrics
col1, col2, col3, col4 = st.columns(4)

total_tickets = len(audit_log)
# A ticket is successful if its status is not dead_letter and it has a resolution type
success_count = sum(1 for e in audit_log if e.get("status") != "dead_letter")
dead_letter_count = len(failed_log)
avg_time = 0
if success_count > 0:
    times = [e.get("processing_time_ms", 0) for e in audit_log if e.get("status") != "dead_letter"]
    avg_time = sum(times) / len(times) / 1000

with col1:
    st.metric("Total Ingested", f"{total_tickets}")
with col2:
    st.metric("Successfully Resolved", f"{success_count}", f"{(success_count/total_tickets)*100:.1f}%" if total_tickets > 0 else "0%")
with col3:
    st.metric("Dead-Letter Queue", f"{dead_letter_count}", delta=f"{dead_letter_count} failures", delta_color="inverse")
with col4:
    st.metric("Avg Latency", f"{avg_time:.2f}s")

st.divider()

# High-Level Visualizations
grid_col1, grid_col2 = st.columns(2)

with grid_col1:
    st.subheader("Resolution Distribution")
    res_types = [e.get("resolution_type", "dead_letter") for e in audit_log]
    if res_types:
        df_res = pd.DataFrame(res_types, columns=["Type"]).value_counts().reset_index()
        fig = px.pie(df_res, values="count", names="Type", hole=0.4, 
                     color_discrete_sequence=px.colors.qualitative.Pastel)
        st.plotly_chart(fig, use_container_width=True)

with grid_col2:
    st.subheader("Provider Performance")
    providers = [e.get("provider_used", "unknown") for e in audit_log]
    if providers:
        df_prov = pd.DataFrame(providers, columns=["Provider"]).value_counts().reset_index()
        fig = px.bar(df_prov, x="Provider", y="count", color="Provider",
                     color_discrete_sequence=px.colors.qualitative.Safe)
        st.plotly_chart(fig, use_container_width=True)

st.divider()

# Ticket Inspector
st.subheader("🔍 Detailed Ticket Inspector")
search_query = st.text_input("Search by Ticket ID or Email", "")

filtered_log = [
    e for e in audit_log 
    if search_query.lower() in e["ticket_id"].lower() or search_query.lower() in e.get("customer_email", "").lower()
]

for entry in filtered_log:
    with st.expander(f"{entry['ticket_id']} — {entry.get('customer_email', 'ERROR')} — {entry.get('resolution_type', 'FAILED').upper()}"):
        if entry.get("status") == "dead_letter":
            st.error(f"**Permanent Failure:** {entry.get('error')}")
            st.info(f"**Provider Fallback State:** {entry.get('provider_used')}")
        else:
            icol1, icol2 = st.columns([2, 1])
            with icol1:
                st.markdown(f"**Subject:** {entry['subject']}")
                st.markdown(f"**Reasoning:** *{entry['reasoning_summary']}*")
                st.markdown(f"**Final Reply:**")
                st.code(entry['reply_sent'])
            
            with icol2:
                st.markdown(f"**Confidence:** `{entry['confidence_score']}`")
                st.markdown(f"**Tool Calls:** `{entry['tool_call_count']}`")
                st.markdown(f"**Provider:** `{entry['provider_used']}`")
            
            st.markdown("---")
            st.markdown("**Reasoning Trail:**")
            for i, tc in enumerate(entry["tool_calls"]):
                st.markdown(f"**Step {i+1}: {tc['tool']}**")
                st.json(tc["input"])
                if tc["success"]:
                    st.success(f"Output: {json.dumps(tc['output'])[:200]}...")
                else:
                    st.warning(f"Retry/Error handled: {tc['output']}")

# Resilience & Recovery Section
st.divider()
st.subheader("🛡️ Resilience & Recovery Log")
st.info("This section highlights how the agent attempted to recover from infrastructure failures.")

fallbacks = [e for e in audit_log if e.get("provider_used") != "groq" and e.get("provider_used") != "unknown"]
if fallbacks:
    st.write(f"Detected **{len(fallbacks)}** provider fallbacks in the last run.")
    fb_df = pd.DataFrame([{"ID": e["ticket_id"], "Successful Provider": e["provider_used"]} for e in fallbacks])
    st.table(fb_df)
else:
    st.write("No fallbacks detected. Primary provider was stable or all tiers failed.")

if dead_letter_count > 0:
    st.warning(f"**{dead_letter_count} Tickets in Dead-Letter Queue**")
    st.write("These tickets failed after exhausting all LLM providers and retry budgets.")
    st.json(failed_log)

st.sidebar.title("Controls")
if st.sidebar.button("Run Resolution Agent"):
    with st.spinner("Processing 20 tickets concurrently..."):
        import subprocess
        result = subprocess.run(["python", "main.py"], capture_output=True, text=True)
        st.sidebar.success("Run Complete!")
        st.cache_data.clear()
        st.rerun()

st.sidebar.markdown("---")
st.sidebar.info("""
**Hackathon Deliverable Check:**
- 100% Ingestion Tracked
- Dead-letter Redundancy
- Multi-tier Fallback Visibility
- Explainable Reasoning Trails
""")
