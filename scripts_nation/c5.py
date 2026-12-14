import pandas as pd, numpy as np, re
R="./"  # 저장소 루트에서 실행
d=pd.read_csv(R+"data/raw_nation/cctv_info_20260930_dl20261110.csv",encoding="cp949",low_memory=False,usecols=["관리기관명","소재지도로명주소","소재지지번주소","설치목적구분","카메라대수","설치연월"])
d=d[~(d["설치연월"]>=202601)]
cr=pd.read_csv(R+"data/raw_nation/crime_region_2025_dl20261110.csv",encoding="cp949")
units=[c for c in cr.columns[2:] if not c.startswith("외국")]
units=[u.replace("부산 진구","부산 부산진구") for u in units]
SIDO={'서울':['서울'],'부산':['부산'],'대구':['대구'],'인천':['인천'],'광주':['광주','전남광주'],'대전':['대전'],'울산':['울산'],'경기도':['경기'],'강원도':['강원'],'충북':['충청북도','충북'],'충남':['충청남도','충남'],'전북':['전북','전라북도'],'전남':['전라남도','전남'],'경북':['경상북도','경북'],'경남':['경상남도','경남'],'제주':['제주']}
def match(txt):
    t=str(txt).replace(" ","").replace("제물포구","중구").replace("영종구","중구").replace("검단구","서구")
    if t.startswith("세종"): return "세종시"
    hits=[]
    for u in units:
        if u=="세종시": continue
        sd,sg=u.split(" ",1)
        if any(t.startswith(p) for p in SIDO[sd]) and sg[:-1] in t[:14]:
            hits.append(u)
    if len(hits)>1:
        full=[h for h in hits if h.split(" ",1)[1] in t] or hits
        L=max(len(h) for h in full); hits=[h for h in full if len(h)==L]
    if not hits:
        cand=[u for u in units if u!="세종시" and t.startswith(u.split(" ",1)[1])]
        if len(cand)==1: hits=cand
    return hits[0] if len(hits)==1 else None
for col in ["관리기관명","소재지도로명주소","소재지지번주소"]:
    m=d[col].map(match) if col=="관리기관명" else d[col].map(match)
    d["u_"+col]=m
d["unit"]=d["u_관리기관명"].fillna(d["u_소재지도로명주소"]).fillna(d["u_소재지지번주소"])
print("연결 비율(카메라 기준): %.1f%%"%(100*d.loc[d.unit.notna(),"카메라대수"].sum()/d["카메라대수"].sum()))
print(d[d.unit.isna()]["관리기관명"].value_counts().head(15).to_string())
pv=d.pivot_table(index="unit",columns="설치목적구분",values="카메라대수",aggfunc="sum").reindex(units).fillna(0)
c=pv["생활방범"]
z=pv.loc[c==0]; print(z.loc[:,z.sum()>0].astype(int).to_string())
print("다목적 포함 0인 곳:",pv.index[(pv["생활방범"]+pv["다목적"])==0].tolist())
print("전체 0인 곳:",pv.index[pv.sum(axis=1)==0].tolist())
pv.to_csv("cctv_units_bypurpose.csv",encoding="utf-8-sig")
print("CCTV 0/결측 지역:",c[c.isna()|(c==0)].index.tolist())
c.rename("n_cctv_crime").to_csv("cctv_units.csv",encoding="utf-8-sig")
zero=c[c.isna()|(c==0)].index
