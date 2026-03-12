import networkx as nx
import matplotlib.pyplot as plt
import pandas as pd
import io

class DependencyVisualizer:
    @staticmethod
    def generate_graph(csv_path):
        df = pd.read_csv(csv_path)
        G = nx.DiGraph()
        
        for _, row in df.iterrows():
            G.add_node(row['className'], risk=row.get('defectProbability', 0.5))
            # In a real tool, we'd parse dependencies. For now, we simulate based on DIT/CBO
            if row['DIT'] > 0:
                # Mock a dependency to a 'Base' class if DIT > 0
                G.add_edge(row['className'], "BaseClass")

        plt.figure(figsize=(10, 6))
        pos = nx.spring_layout(G)
        
        # Color nodes by risk
        node_colors = [G.nodes[n].get('risk', 0) for n in G.nodes]
        
        nodes = nx.draw_networkx_nodes(G, pos, node_color=node_colors, 
                                     cmap=plt.cm.RdYlGn_r, node_size=1000)
        nx.draw_networkx_edges(G, pos, arrowstyle='->', arrowsize=20)
        nx.draw_networkx_labels(G, pos)
        
        plt.title("Class Dependency & Risk Map")
        plt.colorbar(nodes, label="Defect Probability")
        
        buf = io.BytesIO()
        plt.savefig(buf, format="png")
        buf.seek(0)
        return buf
