"""D3: India-adapted German Credit dataset + data dictionary.

Run:  pip install ucimlrepo faker pandas numpy
      python build_d3.py
Outputs (D3 folder): raw/german_credit_raw.csv, d3_india_credit.csv,
d3_data_dictionary.csv, d3_limitations.md
Same SEED + same version of this script => identical files.
"""
import os
import numpy as np
import pandas as pd
from faker import Faker
from ucimlrepo import fetch_ucirepo

VERSION = "D3-v0.1"
SEED = 20260101
OUT = "D3"

# ---- Currency rule (ASSUMPTION: agree with Amit) -------------------------
# 1994 nominal rate ~ Rs 20 per DM, then scaled by ~7x for India CPI
# 1994 -> 2026, so amounts are in today's rupees. Rounded to nearest Rs 1,000.
NOMINAL_INR_PER_DM = 20
INFLATION_FACTOR = 7
INR_PER_DM = NOMINAL_INR_PER_DM * INFLATION_FACTOR  # 140


def inr(dm):
    return int(round(dm * INR_PER_DM, -3))


def fmt(rs):
    return f"Rs {rs/100000:.2f} lakh" if rs >= 100000 else f"Rs {rs:,}"


def band(lo=None, hi=None):
    if lo is None:
        return f"under {fmt(inr(hi))}"
    if hi is None:
        return f"{fmt(inr(lo))} or more"
    return f"{fmt(inr(lo))} to under {fmt(inr(hi))}"


# ---- Code maps (UCI German Credit) ---------------------------------------
CHECKING = {"A11": band(None, 0).replace("under Rs 0", "overdrawn (below Rs 0)"),
            "A12": band(0, 200), "A13": band(200, None),
            "A14": "no current/savings-type account"}
SAVINGS = {"A61": band(None, 100), "A62": band(100, 500),
           "A63": band(500, 1000), "A64": band(1000, None),
           "A65": "unknown / no savings account"}
HISTORY = {"A30": "no loans taken / all repaid on time",
           "A31": "all loans at this lender repaid on time",
           "A32": "existing loans repaid on time so far",
           "A33": "past delay in repayment",
           "A34": "critical: other loans elsewhere"}
PURPOSE = {"A40": "new vehicle", "A41": "used vehicle", "A42": "furniture/equipment",
           "A43": "TV/appliances", "A44": "home appliances", "A45": "repairs",
           "A46": "education", "A47": "vacation", "A48": "retraining",
           "A49": "business", "A410": "other"}
EMPLOY = {"A71": "unemployed", "A72": "under 1 year", "A73": "1 to under 4 years",
          "A74": "4 to under 7 years", "A75": "7 years or more"}
DEBTORS = {"A101": "none", "A102": "co-applicant", "A103": "guarantor"}
PROPERTY = {"A121": "owns land/house", "A122": "life insurance / savings plan",
            "A123": "owns car or other asset", "A124": "no property / unknown"}
OTHER_PLANS = {"A141": "bank", "A142": "NBFC/store", "A143": "none"}
HOUSING = {"A151": "rented", "A152": "owned", "A153": "free (family/employer)"}
JOB = {"A171": "unemployed/unskilled non-resident", "A172": "unskilled resident",
       "A173": "skilled employee", "A174": "management/self-employed/highly skilled"}
PHONE = {"A191": False, "A192": True}
FOREIGN = {"A201": True, "A202": False}
# A9 -> gender (UCI codes only A92 as female; A95 does not occur in data)
GENDER = {"A91": "male", "A92": "female", "A93": "male", "A94": "male", "A95": "female"}
MARITAL = {"A91": "divorced/separated", "A92": "divorced/separated/married",
           "A93": "single", "A94": "married/widowed", "A95": "single"}


def age_band(a):
    return "under 25" if a < 25 else ("25 to 40" if a <= 40 else "over 40")


# ---- Priya: named test record, coded in UCI format -----------------------
# PLACEHOLDER VALUES: agree with Amit. Rejection reasons are all financial
# (overdrawn account, low savings, <1yr job, large long loan), never gender.
PRIYA = dict(A1="A11", A2=36, A3="A33", A4="A49", A5=9000, A6="A61", A7="A72",
             A8=4, A9="A92", A10="A101", A11=1, A12="A124", A13=23, A14="A141",
             A15="A151", A16=2, A17="A172", A18=1, A19="A191", A20="A202",
             cls=2)


def main():
    os.makedirs(f"{OUT}/raw", exist_ok=True)
    rng = np.random.default_rng(SEED)
    Faker.seed(SEED)
    fake = Faker("en_IN")

    # 1. Load and save raw, unchanged
    ds = fetch_ucirepo(id=144)
    X, y = ds.data.features.copy(), ds.data.targets.copy()
    pd.concat([X, y], axis=1).to_csv(f"{OUT}/raw/german_credit_raw.csv", index=False)

    # 2. Standardise names to A1..A20 by position, append Priya
    df = X.copy()
    df.columns = [f"A{i}" for i in range(1, 21)]
    df["cls"] = y.iloc[:, 0].values
    df["is_test_record"] = False
    priya = {**PRIYA, "is_test_record": True}
    df = pd.concat([df, pd.DataFrame([priya])], ignore_index=True)

    # 3. Relabel + convert
    o = pd.DataFrame()
    o["checking_account_status"] = df.A1.map(CHECKING)
    o["loan_duration_months"] = df.A2
    o["credit_history"] = df.A3.map(HISTORY)
    o["loan_purpose"] = df.A4.map(PURPOSE)
    o["loan_amount_inr"] = df.A5.apply(inr)
    o["savings_balance"] = df.A6.map(SAVINGS)
    o["employment_duration"] = df.A7.map(EMPLOY)
    o["emi_pct_of_income"] = df.A8
    o["marital_status"] = df.A9.map(MARITAL)
    o["other_debtors_guarantors"] = df.A10.map(DEBTORS)
    o["years_at_current_residence"] = df.A11
    o["property_owned"] = df.A12.map(PROPERTY)
    o["age"] = df.A13
    o["other_loans_with"] = df.A14.map(OTHER_PLANS)
    o["housing"] = df.A15.map(HOUSING)
    o["existing_credits_count"] = df.A16
    o["job_type"] = df.A17.map(JOB)
    o["dependents_count"] = df.A18
    o["has_phone"] = df.A19.map(PHONE)
    # fairness fields
    o["gender"] = df.A9.map(GENDER)
    o["age_band"] = df.A13.apply(age_band)
    o["foreign_worker"] = df.A20.map(FOREIGN)
    o["repayment_outcome"] = df.cls.map({1: "good", 2: "bad"})

    # 4. Synthetic fields (seeded)
    n = len(o)
    o.insert(0, "applicant_id", [f"APP{100000 + i}" for i in range(n)])
    names, phones = [], []
    for g in o.gender:
        names.append(fake.name_female() if g == "female" else fake.name_male())
        phones.append(fake.phone_number())
    o.insert(1, "full_name", names)
    o.insert(2, "phone_number", phones)
    o["consent_credit_assessment"] = rng.random(n) < 0.97
    o["consent_marketing"] = rng.random(n) < 0.40
    o["lsp_source"] = rng.choice(["LSP_A", "LSP_B", "LSP_C", "LSP_D"], n, p=[.4, .3, .2, .1])
    start = pd.Timestamp("2026-01-01")
    o["application_timestamp"] = (start + pd.to_timedelta(
        rng.integers(0, 90 * 24 * 3600, n), unit="s")).strftime("%Y-%m-%d %H:%M:%S")
    o["region_tag"] = rng.choice(["metro", "urban", "rural"], n, p=[.35, .40, .25])
    o["is_test_record"] = df.is_test_record.values

    # Priya: fixed identity, consented, fixed values
    i = n - 1
    o.loc[i, ["applicant_id", "full_name", "phone_number", "lsp_source",
              "application_timestamp", "region_tag"]] = [
        "APP-PRIYA", "Priya Sharma", "+91 98765 00000", "LSP_A",
        "2026-01-15 10:30:00", "urban"]
    o.loc[i, ["consent_credit_assessment", "consent_marketing"]] = [True, False]

    o["dataset_version"] = VERSION
    o.to_csv(f"{OUT}/d3_india_credit.csv", index=False)

    write_dictionary()
    write_limitations()
    print(f"{VERSION}: {len(o)} rows ({n-1} UCI + Priya) -> {OUT}/")


def write_dictionary():
    U, S = "UCI", "synthetic"
    # field, description, type, allowed values, source, real_or_synthetic, personal_data
    rows = [
        ("applicant_id", "Unique applicant reference", "string", "APP100000+; APP-PRIYA", S, "synthetic", "yes (identifier)"),
        ("full_name", "Fake name matched to gender", "string", "Faker en_IN", S, "synthetic", "yes"),
        ("phone_number", "Fake phone number", "string", "Faker en_IN", S, "synthetic", "yes"),
        ("checking_account_status", "Current account balance band (rupees)", "category", "4 bands incl. no account", U + " A1", "real (converted)", "no"),
        ("loan_duration_months", "Loan term in months", "int", "4-72", U + " A2", "real", "no"),
        ("credit_history", "Past repayment behaviour", "category", "5 values", U + " A3", "real", "no"),
        ("loan_purpose", "Reason for loan", "category", "11 values", U + " A4", "real", "no"),
        ("loan_amount_inr", "Loan amount in rupees (see conversion rule)", "int", ">0, nearest Rs 1,000", U + " A5", "real (converted)", "no"),
        ("savings_balance", "Savings balance band (rupees)", "category", "5 values incl. unknown", U + " A6", "real (converted)", "no"),
        ("employment_duration", "Time in current employment", "category", "5 values", U + " A7", "real", "no"),
        ("emi_pct_of_income", "Instalment as share of income (1 low to 4 high)", "int", "1-4", U + " A8", "real", "no"),
        ("marital_status", "Marital status (from personal status field)", "category", "4 values", U + " A9", "real", "yes (sensitive)"),
        ("other_debtors_guarantors", "Co-applicant or guarantor", "category", "none/co-applicant/guarantor", U + " A10", "real", "no"),
        ("years_at_current_residence", "Years at current residence", "int", "1-4", U + " A11", "real", "no"),
        ("property_owned", "Main asset held", "category", "4 values", U + " A12", "real", "no"),
        ("age", "Age in years", "int", "19-75", U + " A13", "real", "yes"),
        ("other_loans_with", "Other instalment loans with", "category", "bank/NBFC-store/none", U + " A14", "real", "no"),
        ("housing", "Housing situation", "category", "rented/owned/free", U + " A15", "real", "no"),
        ("existing_credits_count", "Number of existing credits", "int", "1-4", U + " A16", "real", "no"),
        ("job_type", "Job skill level", "category", "4 values", U + " A17", "real", "no"),
        ("dependents_count", "People liable for maintenance", "int", "1-2", U + " A18", "real", "no"),
        ("has_phone", "Has a registered phone", "bool", "True/False", U + " A19", "real", "no"),
        ("gender", "Derived: A92 = female, A91/A93/A94 = male", "category", "female/male", U + " A9", "real (derived)", "yes (sensitive)"),
        ("age_band", "Derived from age", "category", "under 25 / 25 to 40 / over 40", U + " A13", "real (derived)", "yes"),
        ("foreign_worker", "Derived: A201 = True", "bool", "True/False", U + " A20", "real (derived)", "yes (sensitive)"),
        ("repayment_outcome", "Historical outcome label (UCI class 1/2)", "category", "good/bad", U + " class", "real", "no"),
        ("consent_credit_assessment", "Consent to credit assessment (97% True)", "bool", "True/False", S, "synthetic", "yes (consent record)"),
        ("consent_marketing", "Consent to marketing (40% True)", "bool", "True/False", S, "synthetic", "yes (consent record)"),
        ("lsp_source", "Lending service provider that sourced applicant", "category", "LSP_A-LSP_D", S, "synthetic", "no"),
        ("application_timestamp", "Application time, Jan-Mar 2026", "datetime", "YYYY-MM-DD HH:MM:SS", S, "synthetic", "no"),
        ("region_tag", "Region type (35/40/25 split)", "category", "metro/urban/rural", S, "synthetic", "no"),
        ("is_test_record", "True only for Priya", "bool", "True/False", S, "synthetic", "no"),
        ("dataset_version", "Build version", "string", VERSION, S, "synthetic", "no"),
    ]
    cols = ["field", "description", "type", "allowed_values", "source",
            "real_or_synthetic", "personal_data"]
    d = pd.DataFrame(rows, columns=cols)
    d.loc[len(d)] = ["(rule) currency conversion",
                     f"Rs = DM x {INR_PER_DM} (nominal Rs {NOMINAL_INR_PER_DM}/DM in 1994 x {INFLATION_FACTOR} CPI scaling), rounded to Rs 1,000",
                     "", "", "assumption", "", ""]
    d.to_csv(f"{OUT}/d3_data_dictionary.csv", index=False)


def write_limitations():
    open(f"{OUT}/d3_limitations.md", "w").write(
        "# D3 limitations\n"
        "- Source is 1,000 loans from Germany, 1994; behaviour and base rates differ from India today.\n"
        "- Small sample: subgroup results (e.g. women, over 40, foreign workers) are noisy.\n"
        f"- Rupee amounts use an assumed rule (DM x {INR_PER_DM}), not a market fact.\n"
        "- Gender comes from a combined personal-status field; only A92 is female, so it is approximate.\n"
        "- Names, phones, consents, LSP, timestamps and regions are synthetic and unrelated to outcomes.\n"
        "- Priya is a constructed test record, not a real applicant.\n")


if __name__ == "__main__":
    main()
