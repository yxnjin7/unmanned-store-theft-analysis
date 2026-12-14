import pandas as pd, numpy as np
R="./"  # 저장소 루트에서 실행
AB={'서울특별시':'서울','부산광역시':'부산','대구광역시':'대구','인천광역시':'인천','광주광역시':'광주','대전광역시':'대전','울산광역시':'울산','세종특별자치시':'세종시','경기도':'경기도','강원특별자치도':'강원도','충청북도':'충북','충청남도':'충남','전북특별자치도':'전북','전라남도':'전남','경상북도':'경북','경상남도':'경남','제주특별자치도':'제주'}
cr=pd.read_csv(R+"data/raw_nation/crime_region_2025_dl20261110.csv",encoding="cp949")
th=cr[cr.iloc[:,1]=="절도범죄"].iloc[0,2:].astype(int); th=th[~th.index.str.startswith("외국")]
th.index=th.index.str.replace("부산 진구","부산 부산진구")
p=pd.read_csv("data/raw_nation/주민등록인구_시도_시_군_구__20261110232312.csv",encoding="cp949",header=[0,1]); p.columns=["name","pop","m","f"]
u=[];s=None
for n in p.name:
    n=n.strip()
    if n=="전국": u.append(None)
    elif n in AB: s=AB[n]; u.append("세종시" if s=="세종시" else None)
    else: u.append(f"{s} {n.replace('통합','')}")
p["unit"]=u; pr=p.dropna(subset=["unit"]).set_index("unit")["pop"]
dy=pd.read_csv("daytime_units.csv",encoding="utf-8-sig",index_col=0)
st=pd.read_csv("nation_counts.csv",encoding="utf-8-sig")
st["unit"]=st.apply(lambda r:"세종시" if r["시도명"].startswith("세종") else AB[r["시도명"]]+" "+r["시군구명"].split()[0],axis=1)
st=st.groupby("unit")[["n_store","n_unmanned"]].sum()
cc=pd.read_csv("cctv_units_bypurpose.csv",encoding="utf-8-sig",index_col=0)
cctv=(cc["생활방범"]+cc["다목적"]).replace(0,np.nan)
df=pd.DataFrame({"n_theft":th}).join(st).join(pr.rename("pop_reg")).join(dy.rename(columns={"상주인구":"pop_res_2020","주간 인구":"pop_day_2020"})).join(cctv.rename("n_cctv_crime"))
df.index.name="unit"; df.insert(0,"sido",df.index.str.split().str[0])
k=df.pop_reg/1e4
df["theft_rate"]=df.n_theft/k; df["unmanned_density"]=df.n_unmanned/k; df["store_density"]=df.n_store/k
df["cctv_density"]=df.n_cctv_crime/k; df["day_ratio"]=df.pop_day_2020/df.pop_res_2020
print(df.shape, df.isna().sum()[df.isna().sum()>0].to_dict())
print(df.describe().T[["mean","min","max"]].round(2).to_string())
df.to_csv(R+"data/processed/nation_2025.csv",encoding="utf-8-sig")
