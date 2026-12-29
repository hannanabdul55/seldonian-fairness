"""Fetch public HMDA home-purchase decisions (approved, approved but not taken, denied).

Source: FFIEC HMDA Data Browser API, https://ffiec.cfpb.gov/documentation/api/data-browser/
Usage: python download.py OUT_DIR [--open-the-seal]
Each state-year is streamed to a temporary CSV, reduced to the columns below and kept as parquet.
"""
import argparse
import concurrent.futures as cf
import pathlib
import subprocess
import time

import pandas as pd

from states import ALL, OPEN, OPEN_YEARS, SEALED, SEALED_YEAR

URL = ("https://ffiec.cfpb.gov/v2/data-browser-api/view/csv?states={s}&years={y}"
       "&actions_taken=1,2,3&loan_purposes=1")
COLS = """activity_year lei state_code county_code census_tract derived_race derived_ethnicity
derived_sex action_taken preapproval loan_type lien_status reverse_mortgage
open-end_line_of_credit business_or_commercial_purpose loan_amount loan_to_value_ratio loan_term
property_value construction_method occupancy_type manufactured_home_secured_property_type
manufactured_home_land_property_interest total_units income debt_to_income_ratio
applicant_credit_score_type applicant_age co-applicant_age co-applicant_race-1
submission_of_application initially_payable_to_institution interest_only_payment balloon_payment
negative_amortization other_nonamortizing_features prepayment_penalty_term intro_rate_period
conforming_loan_limit derived_dwelling_category denial_reason-1 aus-1 tract_population
tract_minority_population_percent ffiec_msa_md_median_family_income tract_to_msa_income_percentage
tract_owner_occupied_units tract_one_to_four_family_homes
tract_median_age_of_housing_units""".split()


def get(job):
    s, y, out = job
    dst = out / f"{s}{y}.parquet"
    if dst.exists():
        return f"{s}{y} have"
    tmp = out / f"{s}{y}.csv"
    for k in range(5):
        r = subprocess.run(["curl", "-sSfL", "--compressed", "-m", "900", "-o", tmp,
                            URL.format(s=s, y=y)], capture_output=True, text=True)
        if r.returncode == 0:
            break
        time.sleep(5 * 2 ** k)
    else:
        return f"{s}{y} FAILED {r.stderr.strip()}"
    d = pd.read_csv(tmp, usecols=COLS, dtype="string")
    d.astype("category").to_parquet(dst, compression="zstd", index=False)
    tmp.unlink()
    return f"{s}{y} {len(d)}"


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("out", type=pathlib.Path)
    a.add_argument("--open-the-seal", action="store_true")
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.open_the_seal:
        jobs = [(s, SEALED_YEAR, a.out) for s in ALL] + [(s, 2024, a.out) for s in SEALED]
    else:
        jobs = [(s, y, a.out) for y in reversed(OPEN_YEARS) for s in OPEN]
    with cf.ThreadPoolExecutor(4) as ex:
        for m in ex.map(get, jobs):
            print(m, flush=True)
