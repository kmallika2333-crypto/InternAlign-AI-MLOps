from pathlib import Path
import json, numpy as np, pandas as pd
ROOT=Path(__file__).resolve().parents[1]
FEATURES=["skill_match","domain_match","degree_match","year_match","experience_match"]
def psi(expected,actual,bins=10):
    edges=np.unique(np.quantile(expected,np.linspace(0,1,bins+1)))
    if len(edges)<3: return 0.0
    edges[0],edges[-1]=-np.inf,np.inf
    e,_=np.histogram(expected,bins=edges); a,_=np.histogram(actual,bins=edges)
    ep=np.clip(e/e.sum(),1e-6,None); ap=np.clip(a/a.sum(),1e-6,None)
    return float(np.sum((ap-ep)*np.log(ap/ep)))
def main():
    reference=pd.read_csv(ROOT/"data"/"ml_training_data.csv"); current=reference[FEATURES].sample(frac=0.35,random_state=7).copy()
    # Simulate a changed input batch for a repeatable educational drift demonstration.
    current["skill_match"]=(current["skill_match"]+15).clip(0,100)
    result={c:round(psi(reference[c].to_numpy(),current[c].to_numpy()),4) for c in FEATURES}
    output={"psi":result,"threshold":0.2,"status":"DRIFT DETECTED" if any(v>0.2 for v in result.values()) else "NO SIGNIFICANT DRIFT","synthetic_demo":True}
    out=ROOT/"artifacts"/"drift_report.json"; out.parent.mkdir(exist_ok=True); out.write_text(json.dumps(output,indent=2)); print(json.dumps(output,indent=2))
if __name__=="__main__": main()
