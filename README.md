# Health Insurance Claim Data Analysis

## Findings

- Gamma regression implemented using the scikit-learn Python machine learning library estimates a 3.03% increase in expected charges per 1-point increase in BMI (ceteris paribus)
- OLS slope is $393.87 in charges (dependent variable) per 1-point BMI (independent variable) unit (also ceteris paribus). Phase 2 implements OLS from scratch, while the pandas rewrite uses scikit-learn.
- Highest and lowest mean charges by region: $14,735.41 in the southeast vs $12,346.94 in the southwest
- 0.52% of claims are over $50,000, representing the tail risk

However, the OLS and Gamma regressions are only correlation in the data and not full causal inference.

## Project structure and rationale

The `phase1.py` and `phase2.py` scripts in `csc108_coursework/` were created for [CSC108](https://utm.calendar.utoronto.ca/course/csc108h5). I expanded the project beyond the scope of the course content in `analysis/`, using pandas to simplify the manual loops in `phase2.py` and scikit-learn for OLS and Gamma regression.

`claims_analysis.py` fully reproduces the `phase2.py` and adds Gamma regression, all in about one-third of the lines and file size compared to `phase2.py`. This is primarily due to pandas and keeping the unit tests in a separate file rather than doctests in the same file.

## Requirements

For the scripts in the folder "pandas analysis", the external libraries pandas and scikit-learn are required.

## Usage

Ensure `insurance.csv` is in the same directory as `phase1.py`, `phase2.py`, or `claims_analysis.py`, then run the Python script:

```bash
python "phase 1\phase1.py"
python "phase 2\phase2.py"
python "pandas analysis\claims_analysis.py"
```
