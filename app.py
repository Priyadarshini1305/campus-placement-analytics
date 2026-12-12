import pandas as pd
import streamlit as st

import agent
import tools

st.set_page_config(page_title="Placement Analytics Agent", layout="wide")
st.title("🎓 Agentic Campus Placement Analytics")

with st.sidebar:
    agent.MODEL = st.text_input("Ollama model", agent.MODEL)
    up = st.file_uploader("Upload placement dataset", type=["csv", "xlsx"])
    use_sample = st.checkbox("Use bundled dataset (Kaggle Campus Recruitment)", value=up is None)

if up is not None:
    df = pd.read_csv(up) if up.name.endswith(".csv") else pd.read_excel(up)
    name = up.name
elif use_sample:
    import os
    path = "Placement_Data_Full_Class.csv" if os.path.exists("Placement_Data_Full_Class.csv") else "placement_sample.csv"
    df = pd.read_csv(path)
    name = path
else:
    st.info("Upload a CSV/Excel file to begin."); st.stop()

target = tools.find_target(df)
c1, c2, c3 = st.columns(3)
c1.metric("Rows", len(df)); c2.metric("Columns", df.shape[1])
if target:
    c3.metric("Placement rate", f"{tools.binary_target(df, target).mean():.1%}")
with st.expander("Data preview & missing values"):
    st.dataframe(df.head(20))
    st.write(df.isna().sum()[df.isna().sum() > 0].rename("missing"))

tab_chat, tab_predict = st.tabs(["💬 Ask the agent", "🔮 Predict a student"])

with tab_chat:
    st.caption("Try: *Which specialisation has the highest placement rate?* · "
               "*Does work experience influence placement?* · "
               "*Plot degree_p distribution for placed vs not placed* · "
               "*Which features matter most for placement?*")
    if "history" not in st.session_state:
        st.session_state.history = []
    for h in st.session_state.history:
        with st.chat_message(h["role"]):
            st.markdown(h["content"])
    q = st.chat_input("Ask a question about your placement data")
    if q:
        st.session_state.history.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Agent working..."):
                    res = agent.ask(df, q)
            except Exception as e:
                st.error(f"Agent failed: {e}\n\nIs Ollama running and the model pulled?")
                st.stop()
            st.markdown(res["answer"])
            if res.get("figure") is not None:
                st.pyplot(res["figure"])
            if res.get("table") is not None:
                st.dataframe(res["table"])
            with st.expander("How this was computed"):
                st.write(" → ".join(res.get("trace", [])))
                if res.get("code"):
                    st.code(res["code"], language="sql" if res["route"] == "sql" else "python")
                st.text(res.get("output", ""))
        st.session_state.history.append({"role": "assistant", "content": res["answer"]})

with tab_predict:
    if not target:
        st.warning("No placement-status column detected.")
    else:
        has_gender = "gender" in df.columns
        use_gender = st.checkbox("Include gender as a model input", value=False,
                                 help="Off by default: removing gender did not change accuracy "
                                      "(ROC-AUC 0.928 vs 0.927 in 5-fold CV), and a placement "
                                      "predictor should not penalise anyone for gender.") if has_gender else True
        excl = () if use_gender else ("gender",)
        key = f"model_{name}_{len(df)}_{use_gender}"
        if key not in st.session_state:
            with st.spinner("Training model..."):
                st.session_state[key] = tools.train_model(df, target, "placement", exclude=excl)
        m = st.session_state[key]
        k1, k2, k3 = st.columns(3)
        k1.metric("Accuracy", f"{m['metrics']['Accuracy']:.1%}")
        k2.metric("F1", f"{m['metrics']['F1']:.2f}")
        k3.metric("ROC-AUC", f"{m['metrics']['ROC-AUC']:.2f}")
        st.caption(f"Measured on {m['n_test']} held-out students, so treat these as indicative, not exact.")
        base = tools.baseline_row(df, m["features"])
        with st.form("student"):
            vals, cols = {}, st.columns(3)
            for i, f in enumerate(m["features"]):
                with cols[i % 3]:
                    if pd.api.types.is_numeric_dtype(df[f]):
                        vals[f] = st.number_input(f, value=float(base[f]))
                    else:
                        opts = sorted(df[f].dropna().unique())
                        vals[f] = st.selectbox(f, opts, index=opts.index(base[f]))
            go = st.form_submit_button("Predict")
        if go:
            p, expl = tools.explain_prediction(m, df, vals)
            st.success(f"Estimated placement probability: {p:.1%}")
            st.markdown(tools.explanation_text(expl))
            chart = expl.set_index("feature")["effect"].mul(100).rename("Effect on probability (points)")
            st.bar_chart(chart)
            with st.expander("Details"):
                st.dataframe(expl.assign(effect=(expl.effect * 100).round(1),
                                         your_value=expl.your_value.astype(str),
                                         typical_value=expl.typical_value.astype(str))
                                 .rename(columns={"effect": "effect (pts)"}))
            st.caption("Each effect compares this student's value with the typical student's value "
                       "(median / most common). Effects are approximate and describe what the model "
                       "learned from past data, not what causes placement. This is an estimate, not a guarantee.")