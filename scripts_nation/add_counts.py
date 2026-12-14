"""추가분석 1단계: 전국 상가정보에서 무인점포를 소매형/서비스형으로 나눠 시군구별로 센다.
원자료는 읽기만 한다. 결과: C:/Temp/ai26_build/add_counts.csv"""
import sys, zipfile, pandas as pd
R = "./"  # 저장소 루트에서 실행
sys.path.insert(0, R + "scripts_nation")
from unmanned_rules import classify

AB = {'서울특별시':'서울','부산광역시':'부산','대구광역시':'대구','인천광역시':'인천','광주광역시':'광주','대전광역시':'대전',
      '울산광역시':'울산','세종특별자치시':'세종시','경기도':'경기도','강원특별자치도':'강원도','강원도':'강원도',
      '충청북도':'충북','충청남도':'충남','전북특별자치도':'전북','전라북도':'전북','전라남도':'전남',
      '경상북도':'경북','경상남도':'경남','제주특별자치도':'제주'}
RETAIL = {"아이스크림", "밀키트", "카페", "기타무인"}   # 판매형 (서울 소방 목록의 무인판매점 정의 + 기타무인)
SERVICE = {"빨래방", "사진관", "스터디카페"}        # 기계·공간 이용형

z = zipfile.ZipFile(R + "data/raw_nation/store_info_202512_dl20261110.zip")
parts = []
for n in z.namelist():
    if not n.endswith(".csv"):
        continue
    with z.open(n) as fh:
        df = pd.read_csv(fh, low_memory=False, usecols=["상호명", "상권업종소분류명", "시도명", "시군구명"])
    df["cat"] = classify(df)
    g = df.groupby(["시도명", "시군구명"])
    parts.append(pd.DataFrame({
        "n_store": g.size(),
        "n_unmanned": g["cat"].apply(lambda s: (s != "").sum()),
        "n_retail": g["cat"].apply(lambda s: s.isin(RETAIL).sum()),
        "n_service": g["cat"].apply(lambda s: s.isin(SERVICE).sum()),
    }).reset_index())
    cats = df.loc[df.cat != "", "cat"].value_counts()
    print(n[-12:], len(df), dict(cats))
st = pd.concat(parts)
st["unit"] = [("세종시" if a.startswith("세종") else AB[a] + " " + b.split()[0]) for a, b in zip(st["시도명"], st["시군구명"])]
out = st.groupby("unit")[["n_store", "n_unmanned", "n_retail", "n_service"]].sum()
print(len(out), out.sum().to_dict())
out.to_csv("C:/Temp/ai26_build/add_counts.csv", encoding="utf-8-sig")
