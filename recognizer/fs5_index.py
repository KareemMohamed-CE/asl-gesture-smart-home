import re,sys,pandas as pd
from pathlib import Path
R=Path(sys.argv[1]); L="ABCDEFGHIKLMNOPQRSTUVWXY"
r=[(s,d.name.upper(),str(p)) for s in "ABCDE" for d in sorted((R/s).iterdir()) if d.is_dir() and d.name.upper() in L for p in sorted(d.glob("color_*"),key=lambda p:[int(t) for t in re.findall(r"\d+",p.name)])]
d=pd.DataFrame(r,columns=["signer","label","path"]); d.to_csv(sys.argv[2],index=False); print(len(d), d.groupby("signer").size().to_dict())
