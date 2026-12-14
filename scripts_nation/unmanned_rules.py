import pandas as pd, numpy as np
def classify(df):
    n=df["상호명"].astype(str).str.replace(" ","",regex=False); s=df["상권업종소분류명"].astype(str)
    c=pd.Series("",index=df.index)
    laundry=(s=="셀프 빨래방")|n.str.contains("빨래방|코인세탁|코인워시|셀프세탁")
    study=(s=="독서실/스터디 카페")&n.str.contains("스터디|카공|열공")
    ice=n.str.contains("아이스크림할인|무인아이스|아이스크림24|픽미픽미|얼음왕국|응응스크르|더까까주까|아이스크림스토리|쮸쮸아이스|마켓모아모아|간식창고|아이스앤스낵|더달달|더사르르|아이스크림판다")|(n.str.contains("아이스크림")&s.isin(["슈퍼마켓","그 외 기타 상품 전문 소매업","편의점"]))
    cafe=(s=="카페")&n.str.contains("무인|24시|데이롱|프리헷|카페인24|카페일분|만월경|나우커피|커피에반하다|커피무카|에그카페24|더리터24|커피봇")
    photo=n.str.contains("인생네컷|포토이즘|포토그레이|하루필름|모노맨션|포토시그니처|돈룩업|픽닷|포토랩플러스|셀프사진|셀프스튜디오|셀픽스|포토매틱|그믐달|포토하임|플랜비스튜디오")
    meal=n.str.contains("밀키트|담꾹|올쿡|밥끼")
    other=n.str.contains("무인")
    for name,m in [("기타무인",other),("밀키트",meal),("사진관",photo),("카페",cafe),("아이스크림",ice),("스터디카페",study),("빨래방",laundry)]:
        c[m]=name   # later assignments win
    return c
