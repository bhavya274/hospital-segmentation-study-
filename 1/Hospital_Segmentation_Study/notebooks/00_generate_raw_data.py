"""
00_generate_raw_data.py
-----------------------
No real hospital extract was supplied, so this script builds a SYNTHETIC but realistic
raw dataset for a fictional 4-clinic network in Hyderabad.  It deliberately reproduces
the three defects named in the brief, plus a few that real extracts always have:

  * diagnosis is free text (abbreviations, typos, mixed case, no codes)
  * age is a plain number in most rows but a date of birth in ~18% of rows
  * GST is counted twice in ~6.5% of bills
  * (extra) mixed date formats, duplicate rows, missing doctor ids, messy
    hospital names / gender / lab-test names, a few extreme bills and refunds

Patients are drawn from 7 hidden behavioural "personas".  The personas are NEVER written
to the raw files - the analysis has to rediscover structure from behaviour alone.

Run:  python 00_generate_raw_data.py        (writes to ../data/raw/)
"""
import numpy as np, pandas as pd, os, random, string

SEED = 42
rng = np.random.default_rng(SEED)
random.seed(SEED)
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
os.makedirs(OUT, exist_ok=True)

START = pd.Timestamp("2023-01-01")
END = pd.Timestamp("2025-12-31")
NDAYS = (END - START).days + 1          # 1096
N_PAT = 45_000

# ------------------------------------------------------------------ master data
HOSP = pd.DataFrame({
    "hospital_id": ["H1", "H2", "H3", "H4"],
    "name": ["Kukatpally", "Secunderabad", "LB Nagar", "Gachibowli"],
    "beds": [25, 35, 30, 30],
    "fee_mult": [0.90, 1.15, 0.85, 1.20],
})
HOSP_NAME_VARIANTS = {
    "H1": ["Kukatpally Community Clinic", "KUKATPALLY CC", "Kukatpally Clinic", "kukatpally"],
    "H2": ["Secunderabad Community Clinic", "SECUNDERABAD CC", "Secunderabad Clinic", "secbad clinic"],
    "H3": ["LB Nagar Community Clinic", "L.B. Nagar CC", "LB Nagar Clinic", "lb nagar"],
    "H4": ["Gachibowli Community Clinic", "GACHIBOWLI CC", "Gachibowli Clinic", "gachibowli"],
}
DEPTS = ["General Medicine", "Cardiology", "Orthopaedics", "Paediatrics",
         "Obstetrics & Gynaecology", "ENT", "Dermatology", "Pulmonology",
         "Gastroenterology", "Endocrinology"]
DEPT_FEE = dict(zip(DEPTS, [300, 700, 600, 400, 600, 450, 500, 600, 600, 600]))
DEPT_PROC = dict(zip(DEPTS, [15000, 120000, 90000, 12000, 55000, 40000, 10000, 18000, 70000, 14000]))
DEPT_LOS = dict(zip(DEPTS, [4, 5, 5, 3, 3, 2, 2, 5, 4, 4]))

# doctors: 3 per hospital x department = 120
docs = []
for h in HOSP.hospital_id:
    for d in DEPTS:
        for k in range(3):
            docs.append((f"D{len(docs)+1:03d}", h, d, rng.integers(2, 31), rng.lognormal(0, 0.55),
                         rng.lognormal(0, 0.15)))
DOC = pd.DataFrame(docs, columns=["doctor_id", "hospital_id", "department", "experience_yrs",
                                  "popularity", "fee_mult"])
DOC["doctor_name"] = ["Dr. " + "".join(random.choices(string.ascii_uppercase, k=1)) + ". " +
                      random.choice(["Reddy", "Rao", "Sharma", "Khan", "Naidu", "Iyer", "Gupta",
                                     "Fatima", "Kumar", "Prasad", "Verma", "Siddiqui", "Joshi", "Pillai"])
                      for _ in range(len(DOC))]
DOC[["doctor_id", "doctor_name", "hospital_id", "department", "experience_yrs"]].to_csv(
    os.path.join(OUT, "doctor_master.csv"), index=False)
HOSP[["hospital_id", "name", "beds"]].to_csv(os.path.join(OUT, "hospital_master.csv"), index=False)

# ------------------------------------------------------------------ diagnosis text
# category -> list of surface forms a clerk might type
DX = {
 "Diabetes/Endocrine": ["T2DM", "type 2 diabetes mellitus", "DM-2", "diabetes mellitus type 2 uncontrolled",
        "sugar high / diabetes", "diabetic neuropathy", "hypothyroidism", "hyperthyroid", "DM with HTN",
        "uncontrolled blood sugar", "thyroid disorder"],
 "Hypertension": ["HTN", "high BP", "hypertension stage 1", "essential hypertension", "uncontrolled hypertension",
        "elevated blood pressure"],
 "Cardiac": ["CAD", "coronary artery disease", "chest pain ?angina", "IHD", "heart failure CCF",
        "palpitations", "unstable angina", "myocardial infarction old"],
 "Respiratory": ["asthma", "COPD", "bronchitis", "pneumonia", "allergic bronchitis", "wheezing episode",
        "bronchial asthma exacerbation", "lower respiratory tract infection"],
 "Fever/Infectious": ["viral fever", "vrl fever", "fever with body pains", "dengue suspected", "typhoid fever",
        "pyrexia of unknown origin", "malaria suspected", "chikungunya", "acute febrile illness"],
 "Gastro": ["gastroenteritis", "loose motions", "acute gastritis", "GERD", "acid reflux", "IBS",
        "gall stones cholelithiasis", "appendicitis", "fatty liver", "abdominal pain ?cause"],
 "Musculoskeletal": ["knee OA", "osteoarthritis knee", "low back ache", "lumbar spondylosis",
        "fracture distal radius", "# neck of femur", "frozen shoulder", "cervical spondylosis", "ACL tear"],
 "Maternity/Gynae": ["ANC visit", "antenatal checkup", "pregnancy 28 wks", "LSCS", "normal delivery",
        "PCOD", "menorrhagia", "fibroid uterus", "post natal review"],
 "Paediatric illness": ["URTI child", "viral fever child", "diarrhoea in child", "bronchiolitis infant",
        "well baby vaccination", "child cough and cold", "paediatric gastroenteritis", "growth monitoring"],
 "ENT": ["tonsillitis", "sinusitis", "otitis media", "allergic rhinitis", "DNS", "ear wax impaction",
        "chronic sinusitis"],
 "Skin": ["eczema", "acne vulgaris", "tinea corporis", "urticaria", "psoriasis", "scabies", "contact dermatitis"],
 "Other": ["general weakness", "body ache", "routine health checkup", "anemia", "vitamin D deficiency",
        "dizziness", "headache"],
}
DEPT_DX = {
 "General Medicine": {"Fever/Infectious": .30, "Hypertension": .15, "Diabetes/Endocrine": .15, "Gastro": .12, "Other": .28},
 "Cardiology": {"Cardiac": .7, "Hypertension": .3},
 "Orthopaedics": {"Musculoskeletal": 1.0},
 "Paediatrics": {"Paediatric illness": .8, "Respiratory": .1, "Fever/Infectious": .1},
 "Obstetrics & Gynaecology": {"Maternity/Gynae": 1.0},
 "ENT": {"ENT": 1.0},
 "Dermatology": {"Skin": 1.0},
 "Pulmonology": {"Respiratory": 1.0},
 "Gastroenterology": {"Gastro": 1.0},
 "Endocrinology": {"Diabetes/Endocrine": 1.0},
}

def mess(s):
    """Apply clerk-style noise to a diagnosis string."""
    r = random.random()
    if r < 0.12 and len(s) > 5:                       # dropped character typo
        i = random.randrange(1, len(s) - 1); s = s[:i] + s[i + 1:]
    elif r < 0.18 and len(s) > 5:                     # swapped chars
        i = random.randrange(1, len(s) - 2); s = s[:i] + s[i + 1] + s[i] + s[i + 2:]
    r = random.random()
    if r < 0.25: s = s.upper()
    elif r < 0.45: s = s.lower()
    elif r < 0.50: s = s.title()
    if random.random() < 0.08: s = s + " "
    if random.random() < 0.05: s = " " + s
    if random.random() < 0.06: s = s + random.choice([" - f/u", " (review)", " c/o 3 days", " ref", ".", " ?"])
    return s

def draw_dx(depts):
    cats, texts = [], []
    for d in depts:
        pc = DEPT_DX[d]
        c = random.choices(list(pc), weights=list(pc.values()))[0]
        cats.append(c); texts.append(mess(random.choice(DX[c])))
    return cats, texts

# ------------------------------------------------------------------ personas
# name, share, age sampler, dept probs
PERS = {
 "A": dict(share=.33, dept={"General Medicine": .35, "Paediatrics": .10, "ENT": .12, "Dermatology": .12, "Orthopaedics": .08, "Gastroenterology": .08, "Obstetrics & Gynaecology": .08, "Pulmonology": .04, "Cardiology": .02, "Endocrinology": .01}),
 "B": dict(share=.18, dept={"General Medicine": .35, "Paediatrics": .10, "ENT": .12, "Dermatology": .12, "Orthopaedics": .08, "Gastroenterology": .08, "Obstetrics & Gynaecology": .08, "Pulmonology": .04, "Cardiology": .02, "Endocrinology": .01}),
 "C": dict(share=.15, dept={"General Medicine": .25, "Endocrinology": .25, "Cardiology": .20, "Pulmonology": .10, "Gastroenterology": .08, "Orthopaedics": .07, "ENT": .03, "Dermatology": .02}),
 "D": dict(share=.06, dept={"Orthopaedics": .30, "Cardiology": .30, "Gastroenterology": .20, "Obstetrics & Gynaecology": .10, "General Medicine": .10}),
 "E": dict(share=.09, dept={"Obstetrics & Gynaecology": .45, "Paediatrics": .45, "General Medicine": .10}),
 "F": dict(share=.10, dept={"General Medicine": .40, "Pulmonology": .30, "Paediatrics": .10, "ENT": .10, "Dermatology": .10}),
 "G": dict(share=.09, dept={"General Medicine": .30, "Endocrinology": .10, "Cardiology": .10, "Orthopaedics": .20, "ENT": .10, "Gastroenterology": .10, "Pulmonology": .10}),
}
keys = list(PERS)
pers = rng.choice(keys, size=N_PAT, p=[PERS[k]["share"] for k in keys])
pid = np.array([f"P{i+1:06d}" for i in range(N_PAT)])
home = rng.choice(HOSP.hospital_id, size=N_PAT, p=[.24, .30, .20, .26])
sex = rng.choice(["M", "F"], size=N_PAT)

# age at 2025-12-31
age_now = np.zeros(N_PAT)
for k, (lo, hi) in {"A": (5, 62), "B": (18, 55), "C": (42, 78), "D": (36, 72), "G": (32, 72), "F": (3, 72)}.items():
    m = pers == k; age_now[m] = rng.uniform(lo, hi, m.sum())
m = pers == "E"
kid = rng.random(m.sum()) < .5
age_now[m] = np.where(kid, rng.uniform(0, 8, m.sum()), rng.uniform(22, 38, m.sum()))
sex[m & np.isin(np.arange(N_PAT), np.where(m)[0][~kid])] = "F"
dob = pd.Timestamp("2025-12-31") - pd.to_timedelta((age_now * 365.25).astype(int), unit="D")
PAT = pd.DataFrame({"patient_id": pid, "persona": pers, "home": home, "sex": sex, "dob": dob})

# ------------------------------------------------------------------ OPD visit counts & dates
def n_visits(k, n):
    if k == "A": return 1 + rng.poisson(0.8, n)
    if k == "B": return 1 + rng.poisson(0.7, n)
    if k == "C": return 3 + rng.poisson(8, n)
    if k == "D": return 1 + rng.poisson(3, n)
    if k == "E": return 1 + rng.poisson(4, n)
    if k == "F": return 2 + rng.poisson(3, n)
    if k == "G": return 2 + rng.poisson(4, n)

def draw_days(k, n):
    if k in ("A", "C", "D"): return rng.integers(0, NDAYS, n)
    if k == "B": return rng.integers(0, 540, n)
    if k == "E": return np.minimum((NDAYS * rng.beta(4, 1.2, n)).astype(int), NDAYS - 1)
    if k == "G": return np.minimum((NDAYS * rng.beta(1, 3, n)).astype(int), NDAYS - 1)
    if k == "F":
        yr = rng.integers(0, 3, n)
        mon = rng.choice(12, n, p=np.array([.04, .03, .04, .04, .04, .13, .17, .17, .12, .06, .08, .08]))
        d = (pd.to_datetime({"year": 2023 + yr, "month": mon + 1, "day": 1}) - START).dt.days.values + rng.integers(0, 28, n)
        return np.minimum(d, NDAYS - 1)

rows = []
for k in keys:
    idx = np.where(pers == k)[0]
    nv = n_visits(k, len(idx))
    pr = np.repeat(idx, nv)
    day = draw_days(k, len(pr))
    rows.append(pd.DataFrame({"pi": pr, "day": day, "persona": k}))
V = pd.concat(rows, ignore_index=True)
# B persona: one-time / lapsed -> compress their visits into the first ~120 days after first visit
b = V.persona == "B"
first_b = V[b].groupby("pi")["day"].transform("min")
V.loc[b, "day"] = np.minimum(first_b + (V.loc[b, "day"] - first_b) % 120, NDAYS - 1)
V = V.sort_values(["pi", "day"]).reset_index(drop=True)
V["visit_date"] = START + pd.to_timedelta(V.day, unit="D")
V["patient_id"] = pid[V.pi]
V["persona_arr"] = V.persona

# department & hospital & doctor
dept = np.empty(len(V), dtype=object)
for k in keys:
    m = (V.persona == k).values
    dd = PERS[k]["dept"]
    dept[m] = rng.choice(list(dd), size=m.sum(), p=np.array(list(dd.values())) / sum(dd.values()))
V["department"] = dept
stay = rng.random(len(V)) < .88
other = rng.choice(HOSP.hospital_id, len(V))
V["hospital_id"] = np.where(stay, home[V.pi], other)

def pick_doctors(df):
    out = np.empty(len(df), dtype=object)
    for (h, d), g in df.groupby(["hospital_id", "department"]).groups.items() if False else []:
        pass
    key = df.hospital_id + "|" + df.department
    for kk in key.unique():
        h, d = kk.split("|")
        sub = DOC[(DOC.hospital_id == h) & (DOC.department == d)]
        w = sub.popularity.values / sub.popularity.sum()
        m = (key == kk).values
        out[m] = rng.choice(sub.doctor_id.values, size=m.sum(), p=w)
    return out
V["doctor_id"] = pick_doctors(V)

V["visit_id"] = [f"OPD{i+1:07d}" for i in range(len(V))]
cats, texts = draw_dx(V.department.tolist())
V["_true_dx"] = cats
V["diagnosis"] = texts

# ------------------------------------------------------------------ Admissions
adm_rows = []
adm_cfg = {"A": .03, "B": .012, "C": None, "D": None, "E": .35, "F": .09, "G": .12}
for k in keys:
    idx = np.where(pers == k)[0]
    if k == "C":
        cnt = rng.choice([0, 1, 2, 3, 4], len(idx), p=[.28, .26, .20, .15, .11])
    elif k == "D":
        cnt = rng.choice([1, 2, 3], len(idx), p=[.50, .35, .15])
    else:
        cnt = (rng.random(len(idx)) < adm_cfg[k]).astype(int)
    pr = np.repeat(idx, cnt)
    if len(pr) == 0: continue
    adm_rows.append(pd.DataFrame({"pi": pr, "persona": k}))
A = pd.concat(adm_rows, ignore_index=True)
A["adm_seq"] = A.groupby("pi").cumcount()
# dept for admission
adept = np.empty(len(A), dtype=object)
ADM_DEPT = {
 "A": {"General Medicine": .4, "Gastroenterology": .3, "Orthopaedics": .15, "ENT": .15},
 "B": {"General Medicine": .6, "Gastroenterology": .4},
 "C": {"General Medicine": .30, "Cardiology": .25, "Endocrinology": .2, "Pulmonology": .15, "Gastroenterology": .10},
 "D": {"Orthopaedics": .33, "Cardiology": .33, "Gastroenterology": .2, "Obstetrics & Gynaecology": .14},
 "E": {"Obstetrics & Gynaecology": .8, "Paediatrics": .2},
 "F": {"Pulmonology": .5, "General Medicine": .3, "Paediatrics": .2},
 "G": {"General Medicine": .3, "Orthopaedics": .3, "Cardiology": .2, "Gastroenterology": .2},
}
for k in keys:
    m = (A.persona == k).values
    if m.sum() == 0: continue
    dd = ADM_DEPT[k]
    adept[m] = rng.choice(list(dd), size=m.sum(), p=np.array(list(dd.values())) / sum(dd.values()))
A["department"] = adept
# admit day: random; for chronic patients, later admissions often land 3-29 days after discharge (readmission)
A["admit_day"] = rng.integers(0, NDAYS - 10, len(A))
los_mean = A.department.map(DEPT_LOS).values.astype(float)
los_mult = A.persona.map({"A": 1, "B": 1, "C": 1.25, "D": 1.6, "E": 1.0, "F": 1.0, "G": 1.1}).values
A["los"] = np.maximum(1, np.round(rng.lognormal(np.log(los_mean * los_mult), 0.45))).astype(int)
A = A.sort_values(["pi", "admit_day"]).reset_index(drop=True)
A["adm_seq"] = A.groupby("pi").cumcount()
# readmission mechanism
readm_p = A.persona.map({"C": .42, "D": .10, "G": .15}).fillna(.05).values
for i in range(1, len(A)):
    if A.pi.iat[i] == A.pi.iat[i - 1]:
        prev_dis = A.admit_day.iat[i - 1] + A.los.iat[i - 1]
        if rng.random() < readm_p[i]:
            A.at[i, "admit_day"] = min(prev_dis + int(rng.integers(3, 30)), NDAYS - 8)
        elif A.admit_day.iat[i] < prev_dis + 31:        # keep non-readmits clearly outside the 30-day window
            A.at[i, "admit_day"] = min(prev_dis + int(rng.integers(31, 300)), NDAYS - 8)
A["discharge_day"] = np.minimum(A.admit_day + A.los, NDAYS - 1)
A["admit_date"] = START + pd.to_timedelta(A.admit_day, unit="D")
A["discharge_date"] = START + pd.to_timedelta(A.discharge_day, unit="D")
A["patient_id"] = pid[A.pi]
stay = rng.random(len(A)) < .90
A["hospital_id"] = np.where(stay, home[A.pi], rng.choice(HOSP.hospital_id, len(A)))
A["doctor_id"] = pick_doctors(A)
A["admission_id"] = [f"ADM{i+1:06d}" for i in range(len(A))]
A["admission_type"] = np.where(rng.random(len(A)) < np.where(A.persona.isin(["C", "F"]), .7, .35), "Emergency", "Elective")
bed_p = {"A": [.6, .25, .12, .03], "B": [.6, .25, .12, .03], "C": [.5, .25, .10, .15], "D": [.15, .25, .50, .10],
         "E": [.4, .3, .3, 0], "F": [.6, .25, .1, .05], "G": [.4, .3, .25, .05]}
bt = np.empty(len(A), dtype=object)
for k in keys:
    m = (A.persona == k).values
    if m.sum(): bt[m] = rng.choice(["General", "Semi-private", "Private", "ICU"], m.sum(), p=bed_p[k])
A["bed_type"] = bt
# fix: if ICU fraction is odd keep as is
acats, atexts = draw_dx(A.department.tolist())
A["diagnosis"] = atexts

# ------------------------------------------------------------------ Labs (attached to OPD visits / admissions)
LAB = {"CBC": 350, "Blood Sugar (FBS)": 120, "HbA1c": 550, "Lipid Profile": 650, "LFT": 700, "KFT": 600,
       "TSH": 400, "Chest X-ray": 500, "ECG": 300, "Urine Routine": 150, "Dengue NS1": 900, "Widal": 300,
       "Vitamin D": 1400, "2D Echo": 1800}
LAB_VAR = {"CBC": ["CBC", "Complete Blood Count", "cbc ", "C.B.C"],
           "Blood Sugar (FBS)": ["FBS", "Fasting Blood Sugar", "blood sugar fasting", "Blood Sugar (FBS)"],
           "HbA1c": ["HbA1c", "HBA1C", "glycated hb", "Hb A1c"],
           "Lipid Profile": ["Lipid Profile", "lipid profile", "LIPID PROFILE", "Lipids"],
           "LFT": ["LFT", "Liver Function Test", "lft"],
           "KFT": ["KFT", "RFT", "Kidney Function Test"],
           "TSH": ["TSH", "Thyroid TSH", "tsh"],
           "Chest X-ray": ["Chest X-ray", "CXR", "X-ray chest", "chest xray"],
           "ECG": ["ECG", "EKG", "ecg"],
           "Urine Routine": ["Urine Routine", "urine r/e", "URINE ROUTINE"],
           "Dengue NS1": ["Dengue NS1", "NS1 antigen", "dengue ns1"],
           "Widal": ["Widal", "widal test"],
           "Vitamin D": ["Vitamin D", "Vit D 25-OH", "vitamin d"],
           "2D Echo": ["2D Echo", "ECHO", "2d echo"]}
DEPT_LAB = {"General Medicine": ["CBC", "Blood Sugar (FBS)", "Urine Routine", "Widal", "Dengue NS1", "Lipid Profile"],
            "Cardiology": ["ECG", "Lipid Profile", "2D Echo", "KFT", "CBC"],
            "Orthopaedics": ["Vitamin D", "CBC", "Chest X-ray"],
            "Paediatrics": ["CBC", "Urine Routine", "Dengue NS1"],
            "Obstetrics & Gynaecology": ["CBC", "Urine Routine", "TSH", "Blood Sugar (FBS)"],
            "ENT": ["CBC", "Chest X-ray"],
            "Dermatology": ["CBC", "Vitamin D"],
            "Pulmonology": ["Chest X-ray", "CBC", "Dengue NS1"],
            "Gastroenterology": ["LFT", "CBC", "Urine Routine", "KFT"],
            "Endocrinology": ["HbA1c", "Blood Sugar (FBS)", "TSH", "Lipid Profile", "KFT"]}
lab_p = V.persona.map({"C": .55, "D": .35, "G": .25, "E": .22, "F": .2, "A": .12, "B": .1}).values * 0.5
take = rng.random(len(V)) < lab_p
nl = 1 + (rng.random(take.sum()) < .35).astype(int) + (rng.random(take.sum()) < .12).astype(int)
Lsrc = V.loc[take, ["visit_id", "patient_id", "hospital_id", "department", "visit_date", "persona"]].copy()
Lsrc = Lsrc.loc[Lsrc.index.repeat(nl)].reset_index(drop=True)
Lsrc["test_std"] = [random.choice(DEPT_LAB[d]) for d in Lsrc.department]
# inpatient labs
Ai = A[["admission_id", "patient_id", "hospital_id", "department", "admit_date", "persona"]].copy()
Ai = Ai.loc[Ai.index.repeat(rng.integers(1, 4, len(Ai)))].reset_index(drop=True)
Ai["test_std"] = [random.choice(DEPT_LAB[d]) for d in Ai.department]
LB = pd.concat([
    pd.DataFrame({"encounter_id": Lsrc.visit_id, "patient_id": Lsrc.patient_id, "hospital_id": Lsrc.hospital_id,
                  "test_date": Lsrc.visit_date, "test_std": Lsrc.test_std}),
    pd.DataFrame({"encounter_id": Ai.admission_id, "patient_id": Ai.patient_id, "hospital_id": Ai.hospital_id,
                  "test_date": Ai.admit_date + pd.to_timedelta(rng.integers(0, 2, len(Ai)), unit="D"),
                  "test_std": Ai.test_std})], ignore_index=True)
LB["test_fee"] = LB.test_std.map(LAB) * rng.lognormal(0, .05, len(LB))
LB["test_fee"] = LB.test_fee.round(0)
LB["abnormal_flag"] = rng.random(len(LB)) < .28
LB["test_name"] = [random.choice(LAB_VAR[t]) for t in LB.test_std]
LB["lab_id"] = [f"LAB{i+1:07d}" for i in range(len(LB))]

# ------------------------------------------------------------------ Billing
doc_fee = DOC.set_index("doctor_id")["fee_mult"]
hosp_fee = HOSP.set_index("hospital_id")["fee_mult"]
pm = V.persona.map({"A": 1, "B": 1, "C": 1.05, "D": 1.3, "E": 1.0, "F": 1.0, "G": 1.1}).values
V["consult_fee"] = (V.department.map(DEPT_FEE).values * V.hospital_id.map(hosp_fee).values *
                    V.doctor_id.map(doc_fee).values * pm * rng.lognormal(0, .12, len(V)))
lab_by_enc = LB.groupby("encounter_id")["test_fee"].sum()
V["lab_fee"] = V.visit_id.map(lab_by_enc).fillna(0)
V["pharmacy"] = np.where(rng.random(len(V)) < .55, rng.lognormal(np.log(220), .8, len(V)) *
                         V.persona.map({"C": 3.5, "D": 1.5}).fillna(1).values, 0)
net_opd = (V.consult_fee + V.lab_fee + V.pharmacy)

rate_choices = np.array([.05, .12, .18])
rate_p = [.5, .3, .2]
opd_b = pd.DataFrame({"encounter_id": V.visit_id, "encounter_type": "OPD", "patient_id": V.patient_id,
                      "hospital_id": V.hospital_id, "bill_date": V.visit_date, "net_amount": net_opd.round(2)})

bed_tariff = {"General": 1500, "Semi-private": 3000, "Private": 5500, "ICU": 12000}
lab_ipd = A.admission_id.map(lab_by_enc).fillna(0)
proc = A.department.map(DEPT_PROC).values * rng.lognormal(np.log(1), .55, len(A)) * \
       A.persona.map({"D": 1.4, "C": 0.7, "E": 0.9}).fillna(0.6).values
net_ipd = A.los * A.bed_type.map(bed_tariff) * A.hospital_id.map(hosp_fee).values + proc + lab_ipd
adm_b = pd.DataFrame({"encounter_id": A.admission_id, "encounter_type": "IPD", "patient_id": A.patient_id,
                      "hospital_id": A.hospital_id, "bill_date": A.discharge_date, "net_amount": net_ipd.round(2)})
B = pd.concat([opd_b, adm_b], ignore_index=True)
B["gst_rate"] = rng.choice(rate_choices, len(B), p=rate_p)
B["gst_amount"] = (B.net_amount * B.gst_rate).round(2)
B["total_amount"] = B.net_amount + B.gst_amount
dbl = rng.random(len(B)) < .065                       # DEFECT: GST counted twice
B.loc[dbl, "total_amount"] = B.net_amount + 2 * B.gst_amount
ext = rng.random(len(B)) < .002                       # a few extreme bills
B.loc[ext, ["net_amount", "gst_amount", "total_amount"]] *= rng.uniform(6, 15, ext.sum())[:, None]
ref = (rng.random(len(B)) < .003) & ~dbl & ~ext      # small refunds
B.loc[ref, ["net_amount", "gst_amount", "total_amount"]] *= -0.3
B["total_amount"] = B.total_amount.round(2)
B["payment_mode"] = rng.choice(["UPI", "Cash", "Card", "Insurance", "Corporate"], len(B), p=[.38, .22, .15, .17, .08])
B["bill_id"] = [f"BILL{i+1:07d}" for i in range(len(B))]
B["bill_date_raw"] = B.bill_date

# ------------------------------------------------------------------ Introduce raw-data defects
def fmt_dates(s, p_alt=.10):
    s = pd.to_datetime(s)
    a = s.dt.strftime("%Y-%m-%d")
    alt = s.dt.strftime("%d-%m-%Y")
    use_alt = rng.random(len(s)) < p_alt
    return np.where(use_alt, alt, a)

def age_or_dob(enc_date, pidx, p_dob=.18):
    d = dob.values[pidx]
    age = ((enc_date.values - d) / np.timedelta64(1, "D") / 365.25).astype(int)
    age = np.clip(age, 0, 100)
    dstr = pd.to_datetime(d).strftime("%d/%m/%Y")
    use = rng.random(len(age)) < p_dob
    return np.where(use, dstr, age.astype(str))

def gender_noise(pidx):
    g = sex[pidx]
    out = []
    for x in g:
        r = random.random()
        if x == "M": out.append("M" if r < .6 else "Male" if r < .9 else random.choice(["male", "MALE", "m"]))
        else: out.append("F" if r < .6 else "Female" if r < .9 else random.choice(["female", "FEMALE", "f"]))
    return out

def hosp_noise(h):
    return [random.choice(HOSPITAL_VARS) if False else random.choice(HOSP_NAME_VARIANTS[x]) for x in h]

# OPD
opd = pd.DataFrame({
    "visit_id": V.visit_id, "patient_id": V.patient_id,
    "visit_date": fmt_dates(V.visit_date),
    "hospital": hosp_noise(V.hospital_id),
    "department": V.department,
    "doctor_id": V.doctor_id,
    "gender": gender_noise(V.pi.values),
    "age_or_dob": age_or_dob(V.visit_date, V.pi.values),
    "diagnosis_text": V.diagnosis,
    "visit_type": np.where(V.groupby("patient_id").cumcount() == 0, "New", "Follow-up"),
})
opd.loc[rng.random(len(opd)) < .02, "doctor_id"] = np.nan
dup = opd.sample(frac=.008, random_state=1)
opd = pd.concat([opd, dup], ignore_index=True).sample(frac=1, random_state=2).reset_index(drop=True)

# Admissions
adm = pd.DataFrame({
    "admission_id": A.admission_id, "patient_id": A.patient_id,
    "admit_date": fmt_dates(A.admit_date), "discharge_date": fmt_dates(A.discharge_date),
    "hospital": hosp_noise(A.hospital_id), "department": A.department, "doctor_id": A.doctor_id,
    "gender": gender_noise(A.pi.values), "age_or_dob": age_or_dob(A.admit_date, A.pi.values),
    "diagnosis_text": A.diagnosis, "admission_type": A.admission_type, "bed_type": A.bed_type})
adm.loc[rng.random(len(adm)) < .015, "doctor_id"] = np.nan
adm = pd.concat([adm, adm.sample(frac=.005, random_state=3)], ignore_index=True).sample(frac=1, random_state=4).reset_index(drop=True)

# Labs
lab = pd.DataFrame({"lab_id": LB.lab_id, "encounter_id": LB.encounter_id, "patient_id": LB.patient_id,
                    "hospital": hosp_noise(LB.hospital_id), "test_date": fmt_dates(LB.test_date),
                    "test_name": LB.test_name, "test_fee": LB.test_fee, "abnormal_flag": LB.abnormal_flag.map({True: "Y", False: "N"})})
lab = pd.concat([lab, lab.sample(frac=.006, random_state=5)], ignore_index=True).sample(frac=1, random_state=6).reset_index(drop=True)

# Billing
bill = pd.DataFrame({"bill_id": B.bill_id, "encounter_id": B.encounter_id, "encounter_type": B.encounter_type,
                     "patient_id": B.patient_id, "hospital": hosp_noise(B.hospital_id),
                     "bill_date": fmt_dates(B.bill_date), "net_amount": B.net_amount, "gst_rate": B.gst_rate,
                     "gst_amount": B.gst_amount, "total_amount": B.total_amount, "payment_mode": B.payment_mode})
bill = pd.concat([bill, bill.sample(frac=.006, random_state=7)], ignore_index=True).sample(frac=1, random_state=8).reset_index(drop=True)

opd.to_csv(os.path.join(OUT, "opd_visits.csv"), index=False)
adm.to_csv(os.path.join(OUT, "admissions.csv"), index=False)
lab.to_csv(os.path.join(OUT, "lab_tests.csv"), index=False)
bill.to_csv(os.path.join(OUT, "billing.csv"), index=False)
# Validation labels for the cleaning step ONLY (true diagnosis category). Not used as a model input.
V[["visit_id", "_true_dx"]].rename(columns={"_true_dx": "true_dx_category"}).to_csv(
    os.path.join(OUT, "validation_diagnosis_labels.csv"), index=False)

tot = len(opd) + len(adm) + len(lab) + len(bill)
print(f"opd_visits {len(opd):,} | admissions {len(adm):,} | lab_tests {len(lab):,} | billing {len(bill):,} | TOTAL {tot:,}")
print("GST double-counted rows:", int(dbl.sum()), "| age given as DOB:", int(opd.age_or_dob.str.contains('/').sum()))
