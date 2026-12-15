"""Download and clean direct radiocarbon dates on extinct North American megafauna.

Source
------
Broughton JM, Weitzel EM (2018). Population reconstructions for humans and megafauna
suggest mixed causes for North American Pleistocene extinctions. Nature Communications
9:5441. doi:10.1038/s41467-018-07897-1.  Supplementary Data 1 (CC BY 4.0).
That table compiles previously published *direct* AMS/conventional dates on bone,
tooth, horn, hoof or hide of extinct taxa from the contiguous US and southern Canada,
already screened to Barnosky & Lindsey "score" >= 11 (the two highest-quality classes).

Calibration curve: IntCal20 (Reimer et al. 2020, Radiocarbon 62), from intcal.org.

What this script does
---------------------
1. downloads the two files into data/raw/ (skips if already present);
2. harmonises taxon names (trailing spaces, an indeterminate "Proboscidean" row is dropped);
3. RE-CALIBRATES every date against IntCal20 with a simple grid method (the OxCal columns
   in the spreadsheet are missing for ~80 rows and contain a few impossible ranges);
4. writes data/megafauna_dates_clean.csv: one row per dated specimen with the calibrated
   median, mean, sd and 95% highest-density-ish interval (central 95%) in years cal BP.

No cohort/window filtering is done here; that is a modelling decision made in
`simulator.load_cohort`.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
RAW = HERE / "data" / "raw"
OUT = HERE / "data" / "megafauna_dates_clean.csv"

URLS = {
    "broughton_weitzel_2018_SD1.xlsx": (
        "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-018-07897-1/"
        "MediaObjects/41467_2018_7897_MOESM4_ESM.xlsx"
    ),
    "intcal20.14c": "https://intcal.org/curves/intcal20.14c",
}


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        dest = RAW / name
        if dest.exists():
            continue
        print("downloading", url)
        r = requests.get(url, timeout=120, headers={"User-Agent": "sbi-course-prototype"})
        r.raise_for_status()
        dest.write_bytes(r.content)


def load_intcal():
    cur = pd.read_csv(RAW / "intcal20.14c", comment="#", header=None,
                      names=["calBP", "c14", "sigma", "d14c", "d14c_sigma"])
    cur = cur.sort_values("calBP")
    grid = np.arange(0, 55001, 5.0)
    mu = np.interp(grid, cur.calBP, cur.c14)
    sd = np.interp(grid, cur.calBP, cur.sigma)
    return grid, mu, sd


def calibrate(c14, err, grid, mu, sd):
    """Posterior over calendar age on `grid` with a flat prior (standard calibration)."""
    s2 = err ** 2 + sd ** 2
    loglik = -0.5 * (c14 - mu) ** 2 / s2 - 0.5 * np.log(s2)
    p = np.exp(loglik - loglik.max())
    p /= p.sum()
    cdf = np.cumsum(p)
    q = lambda a: float(np.interp(a, cdf, grid))
    mean = float((grid * p).sum())
    return dict(cal_median=q(0.5), cal_mean=mean,
                cal_sd=float(np.sqrt((p * (grid - mean) ** 2).sum())),
                cal_lo95=q(0.025), cal_hi95=q(0.975))


def main():
    download()
    d = pd.read_excel(RAW / "broughton_weitzel_2018_SD1.xlsx", sheet_name="Dates", header=1)
    d = d.rename(columns={
        "Taxon": "taxon", "State": "state", "Site": "site",
        "Radiocarbon Lab or Museum #1": "lab_id", "RCYBP": "c14_age", "Error": "c14_err",
        "Material dated2": "material", "Method3": "method", "Score4": "score",
        "Reference": "reference", "Notes": "notes",
    })
    d["c14_age"] = pd.to_numeric(d["c14_age"], errors="coerce")
    d["c14_err"] = pd.to_numeric(d["c14_err"], errors="coerce")
    d = d[d.c14_age.notna() & d.c14_err.notna()].copy()       # drops footnote rows
    d["taxon"] = d["taxon"].astype(str).str.strip()
    n0 = len(d)
    d = d[d.taxon != "Proboscidean"]                           # indeterminate to genus
    d["method"] = d["method"].replace({"MS": "AMS"})           # 'MS' is AMS in the key
    d = d[d.c14_age < 50000]                                   # beyond the calibration curve
    print(f"{n0} dated specimens -> {len(d)} after dropping indeterminate / >50k 14C yr")

    grid, mu, sd = load_intcal()
    cal = pd.DataFrame([calibrate(a, e, grid, mu, sd) for a, e in zip(d.c14_age, d.c14_err)],
                       index=d.index)
    d = pd.concat([d, cal], axis=1)
    cols = ["taxon", "state", "site", "lab_id", "c14_age", "c14_err", "cal_median",
            "cal_mean", "cal_sd", "cal_lo95", "cal_hi95", "material", "method", "score",
            "reference", "notes"]
    d = d[cols].sort_values(["taxon", "cal_median"]).reset_index(drop=True)
    d.to_csv(OUT, index=False, float_format="%.0f")
    print("wrote", OUT, "with", len(d), "rows and", d.taxon.nunique(), "taxa")
    print(d.groupby("taxon").cal_median.agg(["count", "min", "max"]).round(0).to_string())


if __name__ == "__main__":
    main()
