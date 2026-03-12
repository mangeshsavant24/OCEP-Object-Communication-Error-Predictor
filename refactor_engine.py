import re

class RefactorEngine:
    @staticmethod
    def refactor(source_code, risk_df):
        """
        Unified interface to refactor source code based on detected risks.
        """
        corrected_code = source_code
        
        # Identify high-risk classes from the dataframe
        high_risk_classes = risk_df[risk_df['isDefect'] == 1]['className'].tolist()
        
        # 1. Fix Virtual Calls in Constructors for high risk classes
        for cls_name in high_risk_classes:
            constructor_pattern = rf"({cls_name}\s*\([^)]*\)\s*{{)([\s\S]*?)(}})"
            
            def fix_constructor(match):
                header = match.group(1)
                body = match.group(2)
                footer = match.group(3)
                
                # Identify potential virtual calls (heuristic: simple function calls)
                # In research, we'd use a real AST here, but we'll use robust regex
                fixed_body = re.sub(r"(\b[a-zA-Z_]\w*\s*\([^)]*\);)", 
                                  r"// [OCEP FIX] Potential virtual call. Move to post-constructor init().\n        // \1", 
                                  body)
                
                if fixed_body != body:
                    return f"{header}\n        /* OCEP: Virtual call moved from constructor */\n{fixed_body}\n    {footer}"
                return match.group(0)

            corrected_code = re.sub(constructor_pattern, fix_constructor, corrected_code)

        # 2. Add Architectural Risk Index Report
        avg_risk = risk_df['defectProbability'].mean() if not risk_df.empty else 0
        report = f"/**\n * [OCEP RESEARCH REPORT]\n * Architectural Risk Index (ARI): {avg_risk:.2f}\n"
        if avg_risk > 0.5:
            report += " * WARNING: High structural defect probability detected.\n"
        report += " */\n\n"
        
        if not corrected_code.startswith("/**"):
            corrected_code = report + corrected_code

        return corrected_code

if __name__ == "__main__":
    import sys
    import json
    if len(sys.argv) < 3:
        print("Usage: python refactor_engine.py <source_file> <risk_json>")
    else:
        with open(sys.argv[1], 'r') as f:
            source = f.read()
        with open(sys.argv[2], 'r') as f:
            risks = json.load(f)
        
        corrected = RefactorEngine.suggest_corrections(source, risks)
        print(corrected)
