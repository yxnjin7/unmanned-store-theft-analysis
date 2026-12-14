import pandas as pd, numpy as np
R="./"  # 저장소 루트에서 실행
AB={'서울특별시':'서울','부산광역시':'부산','대구광역시':'대구','인천광역시':'인천','광주광역시':'광주','대전광역시':'대전','울산광역시':'울산','세종특별자치시':'세종시','경기도':'경기도','강원특별자치도':'강원도','강원도':'강원도','충청북도':'충북','충청남도':'충남','전북특별자치도':'전북','전라북도':'전북','전라남도':'전남','경상북도':'경북','경상남도':'경남','제주특별자치도':'제주'}
METRO={'서울','부산','대구','인천','광주','대전','울산'}
d=pd.read_csv("data/raw_nation/101_DT_1PA2020_20261110232134.csv",encoding="cp949",header=None,skiprows=1)
d.columns=["name","sex","age","item","u","v","x"]
d=d[(d.sex=="계")&(d.age=="합계")&d.item.isin(["상주인구","주간 인구"])]
# 연속된 같은 지역 블록마다 번호 매기기
blk=(d.name!=d.name.shift()).cumsum(); d=d.assign(blk=blk)
rows=[];sido=None
for b,g in d.groupby("blk",sort=True):
    n=g.name.iloc[0].strip(); vals=dict(zip(g.item,pd.to_numeric(g.v,errors="coerce")))
    if n=="전국": continue
    if n in AB:
        sido=AB[n]
        if sido=="세종시": rows.append(("세종시",vals))
        continue
    if sido=="세종시": continue
    if sido not in METRO and n.endswith("구"): continue  # 일반구는 시 합계에 이미 포함
    unit=f"{sido} {n.replace('통합','')}"
    if unit=="경북 군위군": unit="대구 군위군"
    rows.append((unit,vals))
dy=pd.DataFrame([{"unit":u,**v} for u,v in rows]).groupby("unit").sum()
cr=pd.read_csv(R+"data/raw_nation/crime_region_2025_dl20261110.csv",encoding="cp949")
th=cr[cr.iloc[:,1]=="절도범죄"].iloc[0,2:].astype(int); th=th[~th.index.str.startswith("외국")]
th.index=th.index.str.replace("부산 진구","부산 부산진구"); P=set(th.index)
print(len(dy),"경찰에만",sorted(P-set(dy.index)),"| 여기만",sorted(set(dy.index)-P))
print("합계 상주",dy["상주인구"].sum(),"주간",dy["주간 인구"].sum())
print(dy.loc[["서울 중구","서울 종로구","경기도 수원시","대구 군위군","세종시"]])
dy.to_csv("C:/Temp/ai26_build/daytime_units.csv",encoding="utf-8-sig")
