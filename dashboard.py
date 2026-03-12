import streamlit as st
import pandas as pd
import subprocess
import json
import os
from ml_engine import MLEngine
from visualizer import DependencyVisualizer

st.set_page_config(page_title="OCEP Research Dashboard", layout="wide")

st.title("🛡️ OCEP: Object Communication Error Predictor")
st.markdown("### Research-Grade Software Defect Prediction Pipeline")

# Sidebar for Model Training
st.sidebar.header("ML Pipeline Control")
ml_engine = MLEngine()
if st.sidebar.button("Retrain Model (PROMISE Research Dataset)"):
    with st.spinner("Aggregating PROMISE datasets and optimizing model..."):
        from train_ocep_model import train
        train()
        ml_engine = MLEngine() # Reload
        st.sidebar.success("Model optimized on 11 research projects!")

uploaded_file = st.file_uploader("Upload C++ Source File", type=["cpp", "hpp"])

if uploaded_file:
    with open("temp.cpp", "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    st.info("🔄 Running C++ Static Analysis & ML Inference...")
    
    # 1. Run C++ Analyzer
    try:
        result = subprocess.run(["./ocep_analyzer.exe", "temp.cpp"], capture_output=True, text=True)
        data = json.loads(result.stdout) if result.returncode == 0 and result.stdout.strip() else []
        
        if result.returncode != 0:
            st.warning("⚠️ No classes detected. Ensure your code uses `class Name { ... }` syntax.")
        else:
            # 2. Run ML Engine
            predictions = ml_engine.predict("metrics.csv")
            
            if predictions.empty:
                st.warning("No metrics extracted. Check class definitions.")
                st.stop()
                
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.subheader("📊 Advanced OOP Metrics")
                st.dataframe(predictions[['className', 'DIT', 'NOC', 'CBO', 'RFC', 'WMC', 'LCOM4']])
                
            with col2:
                st.subheader("🚨 Defect Prediction (Random Forest)")
                st.dataframe(predictions[['className', 'defectProbability', 'isDefect']].style.background_gradient(subset=['defectProbability'], cmap='Reds'))

            st.divider()
            
            st.subheader("🤖 Layman's Risk Explanation")
            high_risk_classes = predictions[predictions['defectProbability'] >= 0.5]
            if high_risk_classes.empty:
                st.success("Great news! No significant structural risks were found in your code. It looks clean and maintainable.")
            else:
                st.warning(f"Found {len(high_risk_classes)} class(es) with potential issues. Here's what it means in simple terms:")
                for _, row in high_risk_classes.iterrows():
                    with st.expander(f"Class: {row['className']} (Risk: {row['defectProbability']:.0%})"):
                        explanation = f"**Why is `{row['className']}` risky?**\n\n"
                        reasons = []
                        # Lowered thresholds for small/medium files to ensure specific feedback
                        if row['WMC'] > 2:
                            reasons.append(f"- **Too Complex (WMC={row['WMC']}):** This class has too many methods or complex logic. Think of it like a Swiss Army knife with too many tools—it's hard to use and easy to break. Consider breaking it down.")
                        if row['CBO'] > 2:
                            reasons.append(f"- **Too Dependent (CBO={row['CBO']}):** This class relies on other classes. Like a house of cards, if you change dependencies, this class might break. Try to reduce its reliance on outside components.")
                        if row['LCOM4'] > 1:
                            reasons.append(f"- **Unfocused or scattered (LCOM4={row['LCOM4']}):** The methods in this class don't seem related to each other. It's like putting your kitchen and bathroom appliances in the same room.")
                        if row['DIT'] > 1:
                            reasons.append(f"- **Too deep in the family tree (DIT={row['DIT']}):** This class inherits from multiple parent layers. It's like having many layers of middle management—it makes things complicated and hard to track.")
                        if row['RFC'] > 5:
                            reasons.append(f"- **Does too much (RFC={row['RFC']}):** This class interacts with too many different methods. If something goes wrong, it will be very hard to trace the bug.")
                        
                        if reasons:
                            explanation += "\n".join(reasons)
                        else:
                            # Fallback if metrics are still zero but risk is high (e.g. side effects)
                            explanation += "- This class scored high on the risk model, which usually means it has a combination of small complexities or side-effects that add up to a larger maintenance problem."
                            
                        st.markdown(explanation)
                        
            st.divider()
        
            st.subheader("🛠️ AI-Powered Research Refactor")
            from refactor_engine import RefactorEngine
            
            with open("temp.cpp", "r") as f:
                original_source = f.read()
                
            corrected_source = RefactorEngine.refactor(original_source, predictions)
            
            tab1, tab2 = st.tabs(["Original Source", "Refactored Research Code"])
            with tab1:
                st.code(original_source, language="cpp")
            with tab2:
                st.success("OCEP has generated structural refactors to mitigate architectural risks.")
                st.code(corrected_source, language="cpp")
                st.download_button("Download Refactored Code", corrected_source, file_name="refactored.cpp")

            col3, col4 = st.columns([1, 1])
            
            with col3:
                st.subheader("🕸️ Dependency Risk Graph")
                graph_buf = DependencyVisualizer.generate_graph("metrics.csv")
                st.image(graph_buf)
                
            with col4:
                st.subheader("📈 Risk Heatmap (WMC vs CBO)")
                st.scatter_chart(predictions, x="WMC", y="CBO", color="defectProbability")

            st.divider()
            
            st.subheader("⚙️ BPMN Object Communication Prediction Workflow")
            st.markdown("""
```mermaid
graph TD
    A((Start)) --> B[Fetch Objects based on Pre-fixed Rules]
    B --> C{Rules Optimal?}
    C -- Yes --> D[Learn Fault Communications]
    C -- No --> E[Apply Association Rules]
    E --> F[Append New Faults]
    D --> G[Document Prediction Rules]
    F --> G
    G --> H((Stop))
```
            """)

            st.subheader("🔄 State Transition Fault Communication")
            st.markdown("""
```mermaid
stateDiagram-v2
    [*] --> State1: Fetch Object Name
    State1 --> State1: alphabet self-loop
    State1 --> State2: Keyword (super/extends)
    State2 --> State3: Main Function Object
    State3 --> State4: Constructor Built
    State4 --> [*]: Terminate
```
            """)

    except Exception as e:
        st.error(f"Error processing file: {e}")
else:
    st.write("Please upload a C++ file to begin analysis.")

st.sidebar.title("Innovation Lab")
st.sidebar.info("""
**Patentable Features Active:**
- Dynamic Init-Order Guard
- Side-Effect symbolic Tracer
- Inheritance Debt Metric (IDM)
""")
