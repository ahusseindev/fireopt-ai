# %% [markdown]
# # FireOpt AI — Data & AI Team Notebook (Greater Cairo)
# **Outputs:** `stations.csv` · `districts.csv` · `travel_time.csv` · `params.json` (+ `district_features.csv`, `training_history.csv`, `data_sources.csv`, plots)
# 
# **Design (why it is both large-scale and matches the model document):**
# - The **AI model is trained on a city-scale dataset**: 200 Cairo neighbourhood profiles × 120 months = **24,000 records**, calibrated to **real CAPMAS fire statistics**.
# - The **optimization model uses exactly what the document fixes**: **6 candidate stations × 15 districts × 2 resources**. The 15 districts are real Cairo qisms spread over north, east, centre, south and new-Cairo areas.
# 
# **Data quality:** district **populations** and the **fire totals / monthly pattern / causes** used for calibration are **real (CAPMAS)**. Individual fire records, areas/densities, building features and coordinates are **estimates / simulated** (see `data_sources.csv`).

# %%
import numpy as np, pandas as pd, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.inspection import permutation_importance
rng = np.random.default_rng(42)

# %% [markdown]
# ## 1) The 15 optimization districts and 6 candidate stations (Greater Cairo)
# Populations: CAPMAS estimates for 2023 (Wikipedia "Cairo Governorate", Jan-2023; citypopulation.de, Jul-2023 for Hadayek El-Kobba, Zawya El-Hamra, Rod El-Farag, El-Waily, Old Cairo).
# Densities are **estimates** (area per qism was not retrieved) — replace with CAPMAS areas when available. Coordinates are approximate district centres.
# Stations are **candidate sites**; the model decides which ones to open.

# %%
# id, name, lat, lon, population(real 2023), density_est/km2, building_age, industrial, narrow_streets, incidents/yr, hydrant_cov, waste_land_share
dist_rows = [
 ("D01","Zawya El-Hamra",       30.1050,31.2900,341866,62000,40,0.10,0.75,13,0.40,0.1),
 ("D02","Hadayek El-Kobba",     30.0880,31.2830,339612,38000,45,0.08,0.60,11,0.50,0.08),
 ("D03","Rod El-Farag",         30.1060,31.2420,156505,30000,45,0.35,0.60,12,0.45,0.2),
 ("D04","Ain Shams",            30.1310,31.3200,657226,48000,38,0.12,0.70,12,0.40,0.15),
 ("D05","El-Matareya",          30.1190,31.3140,644436,52000,35,0.10,0.75,13,0.40,0.15),
 ("D06","El-Marg",              30.1500,31.3400,854284,12000,25,0.25,0.55, 9,0.35,0.35),
 ("D07","El-Amreya",            30.1100,31.2700,163206,26000,45,0.15,0.55, 9,0.50,0.12),
 ("D08","El-Waily",             30.0750,31.2760, 85217,34000,60,0.10,0.65, 9,0.55,0.05),
 ("D09","El-Gamaliya (Islamic Cairo)",30.0480,31.2620,38908,30000,75,0.12,0.90,16,0.30,0.03),
 ("D10","Abdeen (Downtown)",    30.0420,31.2480, 40450,24000,80,0.05,0.60,10,0.60,0.02),
 ("D11","Old Cairo",            30.0050,31.2300,268920,22000,50,0.10,0.65, 9,0.45,0.2),
 ("D12","El-Basatin",           29.9900,31.2650,529875,16000,30,0.25,0.60,10,0.35,0.35),
 ("D13","Maadi",                29.9600,31.2600, 94777, 9000,30,0.05,0.25, 4,0.75,0.05),
 ("D14","El-Mokattam",          30.0200,31.3000,239750, 7000,20,0.05,0.45, 6,0.55,0.15),
 ("D15","New Cairo 1",          30.0300,31.4700,136271, 3500, 8,0.05,0.15, 3,0.90,0.1),
]
districts = pd.DataFrame(dist_rows,columns=["district_id","name","lat","lon","population","population_density",
    "building_age","industrial_share","narrow_streets_share","past_incidents","hydrant_coverage","waste_land_share"])
districts["area_km2"] = (districts.population/districts.population_density).round(2)

stations = pd.DataFrame([
 ("S1","Ramses / Downtown",       30.0620,31.2460,1300,0,0),
 ("S2","Shubra / Rod El-Farag",   30.1050,31.2450,1040,0,0),
 ("S3","Nasr City / Heliopolis",  30.0750,31.3300, 870,0,0),
 ("S4","Ain Shams / Matareya",    30.1280,31.3150,1210,0,0),
 ("S5","Sayeda Zeinab / Old Cairo",30.0300,31.2350,950,0,0),
 ("S6","Maadi / Basatin",         29.9800,31.2600,1130,0,0),
], columns=["station_id","name","lat","lon","fixed_cost","cap_trucks","cap_teams"])
districts[["district_id","name","population","population_density","area_km2"]]

# %% [markdown]
# ## 2) Training data — calibrated to REAL CAPMAS fire statistics
# Individual fire records are not public, so the history is **simulated, but calibrated to official CAPMAS numbers** (Annual Report of Fire Accidents in Egypt, 2023):
# 
# | Real figure (CAPMAS 2023) | Value | Used for |
# |---|---|---|
# | Fires in **Cairo Governorate** | **5,993** per year (13.2 % of Egypt's 45,435) | total simulated fires per year = 5,993 |
# | Cairo Governorate population | 10,203,693 (Jan-2023) | neighbourhood populations sum to this |
# | Monthly pattern | **May 11.2 %**, June 9.6 %, **December 5.9 %** (other months interpolated) | seasonality |
# | Where fires happen | **residential buildings 39.2 %**, garbage / waste land **37.6 %** | features `waste_land_share`, building features |
# | Causes | cigarettes/matches 31.2 %, **electrical short circuits 18.4 %** | old buildings & density raise risk |
# 
# **Training set:** 200 Cairo neighbourhood profiles × 120 months = **24,000 records**. Monthly fire counts are drawn from a **Poisson** distribution (real fires are random events), the target is the monthly **fire rate per 100,000 residents**. Validation uses **GroupKFold by neighbourhood** (the model is always tested on neighbourhoods it never saw).

# %%
REAL_CAIRO_FIRES_YEAR = 5993           # CAPMAS 2023, Cairo governorate
REAL_CAIRO_POP        = 10_203_693     # CAPMAS Jan-2023
# monthly shares of annual fires (May, June, Dec are real: 11.2 %, 9.6 %, 5.9 %; others interpolated)
share = np.array([7.8,7.4,8.4,9.6,11.2,9.6,9.2,8.8,8.2,7.4,6.6,5.9]); share = share/share.sum()

n_h = 200
profiles = pd.DataFrame({
 "population_density": np.clip(rng.lognormal(np.log(22000),0.8,n_h),1500,90000),
 "building_age":       rng.uniform(5,80,n_h),
 "industrial_share":   rng.beta(1.2,7,n_h),
 "hydrant_coverage":   rng.uniform(0.25,0.95,n_h),
 "waste_land_share":   rng.beta(1.5,8,n_h),            # garbage / waste land = 37.6 % of real fires
})
profiles["narrow_streets_share"] = np.clip(0.15+1.0*profiles.population_density/90000+rng.normal(0,0.12,n_h),0.05,0.95)
profiles["past_incidents"] = np.clip(2+10*profiles.population_density/60000+0.08*profiles.building_age+rng.normal(0,2,n_h),1,18)
pop = rng.lognormal(0,0.6,n_h); profiles["population"] = pop/pop.sum()*REAL_CAIRO_POP     # sums to the real 10.2 M
profiles["hayy_id"] = np.arange(n_h)

def latent_risk(df):
    return (0.30*df.population_density/60000 + 0.15*df.building_age/80 + 0.20*df.industrial_share
            + 0.15*df.narrow_streets_share + 0.25*df.past_incidents/18 - 0.15*df.hydrant_coverage
            + 0.25*df.waste_land_share
            + 0.45*(df.population_density/60000)*df.narrow_streets_share*(1-df.hydrant_coverage)
            + 0.12*(df.building_age>45))

# annual fire rate per 100k, scaled so the 200 neighbourhoods together give the REAL 5,993 fires/year
raw_rate = np.clip(latent_risk(profiles),0.02,None)**1.5
c = REAL_CAIRO_FIRES_YEAR/((raw_rate*profiles.population/1e5).sum())
profiles["true_rate_year"] = c*raw_rate

YEARS = 10
rows=[]
for y_ in range(YEARS):
    year_effect = rng.normal(1.0,0.05)                         # year-to-year variation
    for m in range(12):
        lam = profiles.true_rate_year*profiles.population/1e5*share[m]*year_effect
        d = profiles.copy(); d["month"]=m+1; d["expected"]=lam; d["fires"]=rng.poisson(lam)
        rows.append(d)
hist = pd.concat(rows,ignore_index=True)
hist["month_sin"]=np.sin(2*np.pi*hist.month/12); hist["month_cos"]=np.cos(2*np.pi*hist.month/12)
hist["rate_month_per100k"] = hist.fires/hist.population*1e5
hist.to_csv("training_history.csv",index=False)
print("records:",hist.shape[0]," | simulated Cairo fires per year:",round(hist.fires.sum()/YEARS)," (real 2023: 5993)")

# %%
FEATURES = ["population_density","building_age","industrial_share","narrow_streets_share",
            "past_incidents","hydrant_coverage","waste_land_share","month_sin","month_cos"]
X, y, g = hist[FEATURES], hist["rate_month_per100k"], hist["hayy_id"]

models = {"Linear Regression": LinearRegression(),
          "Random Forest": RandomForestRegressor(n_estimators=200,max_depth=12,min_samples_leaf=40,random_state=0,n_jobs=-1),
          "Gradient Boosting": GradientBoostingRegressor(random_state=0,subsample=0.7,min_samples_leaf=40)}
gkf = GroupKFold(5)
res = pd.DataFrame({k:cross_val_score(m,X,y,cv=gkf,groups=g,scoring="r2") for k,m in models.items()}).agg(["mean","std"]).T.round(3)
oracle = r2_score(hist.rate_month_per100k, hist.expected/hist.population*1e5)
print("5-fold GroupKFold R2 on noisy monthly counts (unseen neighbourhoods):"); print(res)
print("Upper bound (a model that knows the TRUE rate; limited by Poisson randomness): R2 =",round(oracle,3))

gss = GroupShuffleSplit(n_splits=1,test_size=0.25,random_state=0)
tr,te = next(gss.split(X,y,g))
rf = RandomForestRegressor(n_estimators=300,max_depth=12,min_samples_leaf=40,random_state=0,n_jobs=-1).fit(X.iloc[tr],y.iloc[tr])
pte = rf.predict(X.iloc[te]); t = hist.iloc[te]
true_rate = (t.expected/t.population*1e5)                     # noise-free truth
print("Random Forest on unseen neighbourhoods:")
print("  R2 vs noisy observed monthly rate =",round(r2_score(y.iloc[te],pte),3))
print("  R2 vs TRUE underlying rate        =",round(r2_score(true_rate,pte),3),"  MAE =",round(mean_absolute_error(true_rate,pte),2),"per 100k/month")
rf.fit(X,y)                                   # final model on all data
pi = permutation_importance(rf,X.iloc[te],y.iloc[te],n_repeats=10,random_state=0,n_jobs=-1)
imp = pd.Series(pi.importances_mean,index=FEATURES).sort_values()
imp.plot.barh(title="Random Forest - permutation importance"); plt.tight_layout(); plt.savefig("feature_importance.png",dpi=150); plt.close()
imp.round(3)

# %% [markdown]
# ## 3) Risk score for the 15 districts
# The model predicts the **fire rate per 100,000 residents** for each month; the 12 months are averaged (annual rate). The result is scaled to 0–1 using the 5th–95th percentile of the **200-neighbourhood** predictions and clipped to [0.05, 0.95].

# %%
def annual_rate(df):
    out = np.zeros(len(df))
    for m in range(1,13):
        d = df.copy(); d["month_sin"]=np.sin(2*np.pi*m/12); d["month_cos"]=np.cos(2*np.pi*m/12)
        out += rf.predict(d[FEATURES])/12
    return out*12                                             # fires per 100k per year

lo, hi = np.percentile(annual_rate(profiles),[5,95])
districts["fires_per_100k_year"] = annual_rate(districts).round(1)
districts["risk_score"] = np.clip((annual_rate(districts)-lo)/(hi-lo),0.05,0.95).round(3)
districts["risk_level"] = pd.cut(districts.risk_score,[0,0.4,0.7,1.0],labels=["Low","Medium","High"])
print("Cairo average (real, CAPMAS 2023):",round(REAL_CAIRO_FIRES_YEAR/REAL_CAIRO_POP*1e5,1),"fires per 100k per year")
districts[["district_id","name","fires_per_100k_year","risk_score","risk_level"]].sort_values("risk_score",ascending=False)

# %% [markdown]
# ## 4) Demand formula (agreed with the team)
# ```
# demand_trucks = max(1, ceil(4 * risk_score * population_density / 30000))
# demand_teams  = max(1, ceil(3 * risk_score * population_density / 30000))
# ```
# Need = **likelihood of a serious fire** (risk) × **exposure** (people/buildings per km²). Reference density 30,000/km² = the dense old-district level. For scenario 4 change `risk_score` and call `compute_demand` again; scenario 5 multiplies demand in the affected districts.

# %%
def compute_demand(df, ref_density=30000):
    exposure = df.risk_score*df.population_density/ref_density
    return (np.maximum(1,np.ceil(4*exposure)).astype(int), np.maximum(1,np.ceil(3*exposure)).astype(int))

districts["demand_trucks"], districts["demand_teams"] = compute_demand(districts)
tot_t, tot_m = districts.demand_trucks.sum(), districts.demand_teams.sum()
print("Total demand  trucks:",tot_t," teams:",tot_m)
districts[["district_id","name","risk_score","population_density","demand_trucks","demand_teams"]]

# %% [markdown]
# ## 5) Station capacities, fleet and travel times
# - Fleet `N` = ~75 % of total demand → a **real, visible shortage** in the base case, so the scenarios (+20 % trucks/teams, closed station, ...) have something to improve.
# - Station capacities are sized so that the sum of capacities is ~120 % of the fleet (a station can hold more than the fleet lets it send, so fleet and capacity both matter).
# - Travel time = haversine × 1.3 (road winding) ÷ 30 km/h (emergency vehicles with sirens in Cairo traffic) + 1 min dispatch.

# %%
N_trucks = int(round(0.75*tot_t)); N_teams = int(round(0.75*tot_m))
weights = np.array([1.3,1.0,0.9,1.1,1.0,0.9]); weights/=weights.sum()
def split(total):
    a = np.maximum(2,np.round(total*weights)).astype(int)
    while a.sum()<total: a[np.argmax(weights*total-a)]+=1
    return a
stations["cap_trucks"] = split(int(np.ceil(1.2*N_trucks)))
stations["cap_teams"]  = split(int(np.ceil(1.2*N_teams)))

def haversine(lat1,lon1,lat2,lon2):
    R=6371.0; p1,p2=np.radians(lat1),np.radians(lat2)
    a=np.sin((p2-p1)/2)**2+np.cos(p1)*np.cos(p2)*np.sin(np.radians(lon2-lon1)/2)**2
    return 2*R*np.arcsin(np.sqrt(a))

travel_time = pd.DataFrame([(s.station_id,d.district_id,round(haversine(s.lat,s.lon,d.lat,d.lon)*1.3/30*60+1.0,1))
      for _,s in stations.iterrows() for _,d in districts.iterrows()],columns=["station_id","district_id","minutes"])
nearest = travel_time.groupby("district_id").minutes.min()
print("Nearest-station time: mean",round(nearest.mean(),1),"min, max",nearest.max(),"min")
stations[["station_id","name","fixed_cost","cap_trucks","cap_teams"]]

# %% [markdown]
# ## 6) Parameters

# %%
P = 10*int(stations.fixed_cost.max())                   # rule 5.2:  P >= 10 x max f
params = {"N_trucks":N_trucks,"N_teams":N_teams,"alpha":1,"L":2,"theta":0.5,"T_max":15,"Q":20,
          "P_trucks":P,"P_teams":P}
params

# %% [markdown]
# ## 7) Export, validation and map

# %%
stations.to_csv("stations.csv",index=False)
districts[["district_id","name","lat","lon","population_density","risk_score",
           "demand_trucks","demand_teams"]].to_csv("districts.csv",index=False)
districts[["district_id","name","population","area_km2","population_density","building_age","industrial_share",
           "narrow_streets_share","past_incidents","hydrant_coverage","waste_land_share","fires_per_100k_year","risk_score","risk_level"]].to_csv("district_features.csv",index=False)
travel_time.to_csv("travel_time.csv",index=False)
json.dump(params,open("params.json","w"),indent=2)

assert len(stations)==6 and len(districts)==15 and len(travel_time)==90
assert travel_time.groupby("district_id").size().eq(6).all()
assert districts.risk_score.between(0,1).all()
assert districts[["demand_trucks","demand_teams"]].ge(1).all().all()
assert params["P_trucks"]>=10*stations.fixed_cost.max()
assert stations.cap_trucks.sum()>=params["N_trucks"] and stations.cap_teams.sum()>=params["N_teams"]
assert stations.isna().sum().sum()==0 and districts.isna().sum().sum()==0
print("High-risk districts (r >= theta):",list(districts[districts.risk_score>=params["theta"]].district_id))

fig,ax=plt.subplots(figsize=(7.5,7))
sc=ax.scatter(districts.lon,districts.lat,c=districts.risk_score,cmap="YlOrRd",s=80+districts.demand_trucks*40,edgecolor="k",zorder=2)
for _,d in districts.iterrows(): ax.annotate(d.district_id,(d.lon,d.lat),fontsize=8,ha="center",va="center")
ax.scatter(stations.lon,stations.lat,marker="^",c="navy",s=150,zorder=3,label="Candidate station")
for _,s in stations.iterrows(): ax.annotate(s.station_id,(s.lon,s.lat),xytext=(6,6),textcoords="offset points",color="navy",fontsize=9)
plt.colorbar(sc,label="Risk score"); ax.legend(); ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
ax.set_title("FireOpt AI - Greater Cairo: candidate stations and district risk"); plt.tight_layout(); plt.savefig("fireopt_map.png",dpi=150); plt.close()
print("All files exported OK")
