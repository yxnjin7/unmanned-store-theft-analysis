"""추가분석 (발표 피드백 반영): 무인점포 밀도가 '대리'하는 지역 특성 탐색
1) 상관 탐색  2) 단계별 회귀 + 하나씩 넣기 + VIF  3) 소매형/서비스형 구분  4) 서울 보조분석(과거 절도율 등)
원자료는 읽기만 한다. 결과 표·그림은 outputs/ 에 add_ 접두어로 저장."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor

R = "./"  # 저장소 루트에서 실행
TB, FG = R + "outputs/tables/", R + "outputs/figures/"
for f in ["NotoSansKR-VF.ttf", "NotoSansKR-Regular.ttf"]:
    p = os.path.join(r"C:\Windows\Fonts", f)
    if os.path.exists(p): fm.fontManager.addfont(p)
plt.rcParams.update({"font.family": "Noto Sans KR", "axes.unicode_minus": False, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#9a9893"
AB = {'서울특별시':'서울','부산광역시':'부산','대구광역시':'대구','인천광역시':'인천','광주광역시':'광주','대전광역시':'대전',
      '울산광역시':'울산','세종특별자치시':'세종시','경기도':'경기도','강원특별자치도':'강원도','강원도':'강원도',
      '충청북도':'충북','충청남도':'충남','전북특별자치도':'전북','전라북도':'전북','전라남도':'전남',
      '경상북도':'경북','경상남도':'경남','제주특별자치도':'제주'}
METRO = {'서울','부산','대구','인천','광주','대전','울산'}
def unit(sido, sgg):
    s = AB[sido]
    return "세종시" if s == "세종시" else f"{s} {sgg}"

# ============ 전국 자료 결합 ============
nat = pd.read_csv(R + "data/processed/nation_2025.csv", encoding="utf-8-sig").set_index("unit")
print("nation", len(nat))
cnt = pd.read_csv("C:/Temp/ai26_build/add_counts.csv", encoding="utf-8-sig").set_index("unit")
assert (cnt.n_unmanned.reindex(nat.index) == nat.n_unmanned).all(), "무인점포 수가 본분석과 다름"
nat = nat.join(cnt[["n_retail", "n_service"]])

area = pd.read_csv(R + "data/raw_nation/area_sigungu_2024_dl20261124.csv", encoding="utf-8")
area.index = [unit(a, b) for a, b in zip(area.sido, area.sigungu)]
chk = area.groupby("sido").area_km2.sum().round(2)
print("면적 시도 합 점검 (서울 605.21, 경기 10201.22, 경북 18428.07):", chk[["서울특별시", "경기도", "경상북도"]].tolist())
hh = pd.read_csv(R + "data/raw_nation/hh_oneperson_2025_dl20261124.csv", encoding="utf-8")
hh.index = [unit(a, b) for a, b in zip(hh.sido, hh.sigungu)]
miss = set(nat.index) - set(area.index) | set(nat.index) - set(hh.index)
print("면적/1인가구 매칭 실패:", sorted(miss))
assert not miss
nat = nat.join(area.area_km2).join(hh[["hh_total", "hh_one"]])

# 2020 상주인구 연령·통학 유입 (KOSIS 101_DT_1PA2020, p3.py와 같은 단위 규칙)
d = pd.read_csv(R + "data/raw_nation/pop_daytime_2020_dl20261110.csv", encoding="cp949", header=None, skiprows=1)
d.columns = ["name", "sex", "age", "item", "u", "v", "x"]
d = d[d.sex == "계"].copy(); d["v"] = pd.to_numeric(d.v)
d["blk"] = (d.name != d.name.shift()).cumsum()
rows, sido = [], None
for b, g in d.groupby("blk", sort=True):
    n = g.name.iloc[0].strip()
    if n == "전국": continue
    if n in AB:
        sido = AB[n]
        if sido == "세종시": rows.append(("세종시", g))
        continue
    if sido == "세종시": continue
    if sido not in METRO and n.endswith("구"): continue
    u = f"{sido} {n.replace('통합','')}"
    if u == "경북 군위군": u = "대구 군위군"
    rows.append((u, g))
rec = []
for u, g in rows:
    res = g[g.item == "상주인구"].set_index("age").v
    rec.append(dict(unit=u, res_total=res["합계"], res_young=res[["15~19세", "20~24세", "25~29세"]].sum(),
                    commute_school=g[(g.item == "유입 인구-통학") & (g.age == "합계")].v.iloc[0]))
age = pd.DataFrame(rec).groupby("unit").sum()
assert set(nat.index) <= set(age.index), sorted(set(nat.index) - set(age.index))
nat = nat.join(age)

cr = pd.read_csv(R + "data/raw_nation/crime_region_2025_dl20261110.csv", encoding="cp949")
cr = cr[[c for c in cr.columns if not c.startswith("외국")]].rename(columns={"부산 진구": "부산 부산진구"})
viol = cr[cr["범죄대분류"] == "폭력범죄"].iloc[:, 2:].astype(int).sum()
nat["n_violent"] = viol.reindex(nat.index)

k = nat.pop_reg / 1e4
nat["store_x_density"] = (nat.n_store - nat.n_unmanned) / k          # 상권 규모 (무인점포 제외 상가)
nat["retail_density"] = nat.n_retail / k
nat["service_density"] = nat.n_service / k
nat["log_pop_density"] = np.log(nat.pop_reg / nat.area_km2)
nat["young_share"] = nat.res_young / nat.res_total * 100            # 15~29세 비율 (%)
nat["school_inflow"] = nat.commute_school / nat.res_total * 100     # 통학 유입 / 상주인구 (%)
nat["one_share"] = nat.hh_one / nat.hh_total * 100                  # 1인가구 비율 (%)
nat["violent_rate"] = nat.n_violent / k
nat.to_csv(R + "data/processed/nation_2025_add.csv", encoding="utf-8-sig")

LAB = {"theft_rate": "절도율", "unmanned_density": "무인점포 밀도", "store_x_density": "상가 밀도(무인 제외)",
       "log_pop_density": "인구밀도(log)", "young_share": "15~29세 비율", "school_inflow": "통학 유입 비율",
       "one_share": "1인가구 비율", "day_ratio": "주간/상주 인구", "cctv_density": "CCTV 밀도", "violent_rate": "폭력범죄율"}

# ============ 1) 상관 탐색 ============
cols = list(LAB)
CM = nat[cols].corr().round(3); CM.index = CM.columns = [LAB[c] for c in cols]
CM.to_csv(TB + "add_corr_nation.csv", encoding="utf-8-sig")
fig, ax = plt.subplots(figsize=(8.5, 7))
im = ax.imshow(CM.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(CM))); ax.set_xticklabels(CM.columns, rotation=45, ha="right")
ax.set_yticks(range(len(CM))); ax.set_yticklabels(CM.index)
for i in range(len(CM)):
    for j in range(len(CM)):
        ax.text(j, i, f"{CM.values[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                color="white" if abs(CM.values[i, j]) > 0.6 else "black")
fig.colorbar(im, ax=ax, shrink=0.75); ax.set_title("전국 229개 시군구 상관행렬 (Pearson)")
fig.tight_layout(); fig.savefig(FG + "add_corr_heatmap_nation.png", dpi=200); plt.close(fig)

fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
for ax, c in zip(axs, ["store_x_density", "log_pop_density", "young_share"]):
    ax.scatter(nat[c], nat.unmanned_density, s=14, color=BLUE, alpha=.7)
    b = np.polyfit(nat[c], nat.unmanned_density, 1); xs = np.linspace(nat[c].min(), nat[c].max(), 20)
    ax.plot(xs, np.polyval(b, xs), color=ORANGE, lw=2)
    ax.set_xlabel(LAB[c]); ax.set_ylabel("무인점포 밀도 (개/1만 명)")
    ax.set_title(f"r = {nat[[c, 'unmanned_density']].corr().iloc[0, 1]:.2f}")
fig.suptitle("무인점포는 어떤 지역에 많은가 (전국 229개 시군구)"); fig.tight_layout()
fig.savefig(FG + "add_scatter_factors.png", dpi=200); plt.close(fig)

# ============ 2) 단계별 회귀 (같은 표본) ============
D = nat.dropna(subset=["cctv_density"]).copy()
print("회귀 표본", len(D))
G = {"기본 통제": "cctv_density + day_ratio",
     "상권": "store_x_density",
     "인구·연령": "log_pop_density + young_share + school_inflow + one_share"}
steps = [("(1) 무인점포만", "unmanned_density"),
         ("(2) + CCTV·주간인구 [본모형]", "unmanned_density + " + G["기본 통제"]),
         ("(3) + 상권", "unmanned_density + " + G["기본 통제"] + " + " + G["상권"]),
         ("(4) + 인구·연령", "unmanned_density + " + G["기본 통제"] + " + " + G["상권"] + " + " + G["인구·연령"]),
         ("(5) (4) + 시도 고정효과", "unmanned_density + " + G["기본 통제"] + " + " + G["상권"] + " + " + G["인구·연령"] + " + C(sido)")]
def fit(rhs, data=D):
    return smf.ols("theft_rate ~ " + rhs, data).fit(cov_type="HC3")
rows, models = [], {}
for name, rhs in steps:
    m = fit(rhs); models[name] = m
    ci = m.conf_int().loc["unmanned_density"]
    rows.append(dict(모형=name, beta1=m.params.unmanned_density, se=m.bse.unmanned_density, p=m.pvalues.unmanned_density,
                     ci_lo=ci[0], ci_hi=ci[1], R2=m.rsquared, adjR2=m.rsquared_adj, n=int(m.nobs)))
SW = pd.DataFrame(rows).round(4); SW.to_csv(TB + "add_stepwise_nation.csv", index=False, encoding="utf-8-sig")
print(SW.to_string())

# 전체 계수표 (모형 4)
m4 = models["(4) + 인구·연령"]
full = pd.DataFrame({"coef": m4.params, "se_HC3": m4.bse, "p": m4.pvalues}).round(4)
full.to_csv(TB + "add_model4_full.csv", encoding="utf-8-sig"); print(full.to_string())
# 시도 클러스터 SE (모형 4)
m4c = smf.ols("theft_rate ~ " + steps[3][1], D).fit(cov_type="cluster", cov_kwds={"groups": D["sido"]}, use_t=True)
print("모형4 시도 클러스터: b=%.3f p=%.3f" % (m4c.params.unmanned_density, m4c.pvalues.unmanned_density))

# 하나씩 넣기 (본모형 + 요인 1개)
one = []
base = "unmanned_density + " + G["기본 통제"]
for c in ["store_x_density", "log_pop_density", "young_share", "school_inflow", "one_share", "violent_rate"]:
    m = fit(base + " + " + c); ci = m.conf_int().loc["unmanned_density"]
    one.append(dict(추가요인=LAB[c], beta1=m.params.unmanned_density, p=m.pvalues.unmanned_density, ci_lo=ci[0], ci_hi=ci[1],
                    요인계수=m.params[c], 요인p=m.pvalues[c], R2=m.rsquared,
                    변화율=(m.params.unmanned_density / models[steps[1][0]].params.unmanned_density - 1) * 100))
ONE = pd.DataFrame(one).round(4); ONE.to_csv(TB + "add_oneatatime_nation.csv", index=False, encoding="utf-8-sig")
print(ONE.to_string())

# VIF (모형 4)
X = m4.model.exog; names = m4.model.exog_names
VIF = pd.DataFrame({"변수": names, "VIF": [variance_inflation_factor(X, i) for i in range(X.shape[1])]})
VIF = VIF[VIF.변수 != "Intercept"].round(2); VIF.to_csv(TB + "add_vif_nation.csv", index=False, encoding="utf-8-sig")
print(VIF.to_string())

# 계수 변화 그림
fig, ax = plt.subplots(figsize=(8.5, 4.2))
lab = [r["모형"] for r in rows][::-1]
for i, r in enumerate(rows[::-1]):
    c = ORANGE if r["ci_lo"] <= 0 else BLUE
    ax.plot([r["ci_lo"], r["ci_hi"]], [i, i], color=c, lw=3); ax.plot(r["beta1"], i, "o", color=c, ms=9)
    ax.text(r["ci_hi"] + .15, i, f"{r['beta1']:+.2f} (p={r['p']:.3f})", va="center", fontsize=10)
ax.axvline(0, color="k", lw=1, ls="--"); ax.set_yticks(range(len(lab))); ax.set_yticklabels(lab)
ax.set_xlabel("무인점포 밀도 계수 β1 (점 = 추정값, 선 = 95% 신뢰구간, HC3)")
ax.set_title("통제변수를 단계적으로 넣을 때 β1의 변화 (전국, n = %d)" % len(D))
fig.tight_layout(); fig.savefig(FG + "add_stepwise_coef.png", dpi=200); plt.close(fig)

# ============ 3) 소매형 / 서비스형 ============
ts = []
for name, rhs in [("본모형 통제", G["기본 통제"]), ("+ 상권", G["기본 통제"] + " + " + G["상권"]),
                  ("+ 상권·인구·연령", G["기본 통제"] + " + " + G["상권"] + " + " + G["인구·연령"])]:
    m = fit("retail_density + service_density + " + rhs)
    for v in ["retail_density", "service_density"]:
        ci = m.conf_int().loc[v]
        ts.append(dict(자료="전국", 통제=name, 유형={"retail_density": "판매형", "service_density": "서비스형"}[v],
                       beta=m.params[v], p=m.pvalues[v], ci_lo=ci[0], ci_hi=ci[1], n=int(m.nobs)))
print("판매형/서비스형 상관:", round(D[["retail_density", "service_density"]].corr().iloc[0, 1], 3),
      "| 전국 비중 판매형 %.1f%%" % (D.n_retail.sum() / D.n_unmanned.sum() * 100))

# ============ 4) 서울 보조분석 ============
gu = pd.read_csv(R + "data/processed/gu_2025.csv", encoding="utf-8-sig").set_index("gu")
c5 = pd.read_csv(R + "data/raw/crime5_2000-2025_dl20261103.csv", header=[0, 1, 2])
c5 = c5.iloc[1:]; key = c5.columns[1]
c5 = c5.set_index(key)
th19 = pd.to_numeric(c5[("2019", "합계", "절도")].astype(str).str.replace(",", ""), errors="raise")
th19 = th19.drop("소계", errors="ignore")
assert set(gu.index) <= set(th19.index), sorted(set(gu.index) - set(th19.index))
gu["theft_rate_2019"] = th19.reindex(gu.index) / gu.pop_reg * 1e4      # 2019 절도 / 2025 인구 (근사)
hs = hh[hh.sido == "서울특별시"].set_index("sigungu")
gu["one_share"] = (hs.hh_one / hs.hh_total * 100).reindex(gu.index)
gu["retail_density"] = gu.n_unmanned_shop / gu.pop_reg * 1e4
gu["service_density"] = (gu.n_unmanned - gu.n_unmanned_shop) / gu.pop_reg * 1e4
gu["log_pop_density"] = np.log(gu.pop_density)
print("서울 결측:", gu[["theft_rate_2019", "one_share"]].isna().sum().to_dict(), len(gu))
SLAB = {"retail_emp_density": "도소매 종사자 밀도", "theft_rate_2019": "2019년 절도율 (과거 범죄)",
        "log_pop_density": "인구밀도(log)", "school_density": "초등학교 밀도", "one_share": "1인가구 비율"}
srows = []
b0 = smf.ols("theft_rate ~ unmanned_density + cctv_density + float_ratio", gu).fit(cov_type="HC3")
srows.append(dict(추가요인="(본모형)", beta1=b0.params.unmanned_density, p=b0.pvalues.unmanned_density,
                  ci_lo=b0.conf_int().loc["unmanned_density"][0], ci_hi=b0.conf_int().loc["unmanned_density"][1],
                  요인계수=np.nan, 요인p=np.nan, R2=b0.rsquared))
for c, l in SLAB.items():
    m = smf.ols(f"theft_rate ~ unmanned_density + cctv_density + float_ratio + {c}", gu).fit(cov_type="HC3")
    ci = m.conf_int().loc["unmanned_density"]
    srows.append(dict(추가요인=l, beta1=m.params.unmanned_density, p=m.pvalues.unmanned_density, ci_lo=ci[0], ci_hi=ci[1],
                      요인계수=m.params[c], 요인p=m.pvalues[c], R2=m.rsquared))
SE = pd.DataFrame(srows).round(4); SE.to_csv(TB + "add_seoul_controls.csv", index=False, encoding="utf-8-sig")
print(SE.to_string())
print("서울 상관(무인점포 밀도와):", gu[["unmanned_density"] + list(SLAB)].corr().iloc[0, 1:].round(3).to_dict())
print("서울 상관(2019 vs 2025 절도율):", round(gu[["theft_rate", "theft_rate_2019"]].corr().iloc[0, 1], 3))
m = smf.ols("theft_rate ~ retail_density + service_density + cctv_density + float_ratio", gu).fit(cov_type="HC3")
for v in ["retail_density", "service_density"]:
    ci = m.conf_int().loc[v]
    ts.append(dict(자료="서울", 통제="본모형 통제", 유형={"retail_density": "판매형", "service_density": "서비스형"}[v],
                   beta=m.params[v], p=m.pvalues[v], ci_lo=ci[0], ci_hi=ci[1], n=int(m.nobs)))
TS = pd.DataFrame(ts).round(4); TS.to_csv(TB + "add_type_split.csv", index=False, encoding="utf-8-sig")
print(TS.to_string())

# 유형 그림 (전국)
t = TS[TS.자료 == "전국"].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(8.5, 4))
for i, r in t.iloc[::-1].reset_index(drop=True).iterrows():
    c = BLUE if r.유형 == "판매형" else ORANGE
    ax.plot([r.ci_lo, r.ci_hi], [i, i], color=c, lw=3); ax.plot(r.beta, i, "o", color=c, ms=9)
    ax.text(r.ci_hi + .3, i, f"{r.beta:+.2f} (p={r.p:.3f})", va="center", fontsize=10)
ax.set_yticks(range(len(t))); ax.set_yticklabels([f"{a} · {b}" for a, b in zip(t.유형[::-1], t.통제[::-1])])
ax.axvline(0, color="k", lw=1, ls="--"); ax.set_xlabel("유형별 밀도 계수 (95% 신뢰구간, HC3)")
ax.set_title("판매형 vs 서비스형 무인점포 (전국, n = %d)" % len(D))
fig.tight_layout(); fig.savefig(FG + "add_type_split.png", dpi=200); plt.close(fig)

# 서술통계
desc = nat[cols + ["retail_density", "service_density"]].describe().T[["count", "mean", "std", "min", "50%", "max"]].round(2)
desc.index = [LAB.get(c, c) for c in desc.index]
desc.to_csv(TB + "add_descriptives_nation.csv", encoding="utf-8-sig"); print(desc.to_string())
print("DONE")
