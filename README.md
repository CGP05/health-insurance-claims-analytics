# [CSC108](https://utm.calendar.utoronto.ca/course/csc108h5): Health Insurance Claim Data Analysis

## Findings

- Gamma regression implemented using the scikit-learn Python machine learning library estimates a 3.03% increase in expected charges per 1-point increase in BMI (ceteris paribus)
- OLS slope is $393.87 in charges (dependent variable) per 1-point BMI (independent variable) unit (also ceteris paribus). Phase 2 implements OLS from scratch, while the pandas rewrite uses scikit-learn.
- Highest and lowest mean charges by region: $14,735.41 in the southeast vs $12,346.94 in the southwest
- 0.52% of claims are over $50,000, representing the tail risk

## Rewrite with external libraries

Since `phase2.py` (and `phase1.py`) were created as part of an assignment for [CSC108](https://utm.calendar.utoronto.ca/course/csc108h5), I expanded the project by incorporating external libraries beyond the scope of the course. Using pandas significantly compacted the script compared to the manual loops in `phase2.py`. The scikit-learn machine learning library is used to run OLS linear regression and Gamma regression.

Even though `claims_analysis.py` does everything that `phase2.py` does as well as Gamma regression, it is about one third of both the amount of lines and file size of `phase2.py`. This is mostly due to the use of pandas and unittests in a different file rather than doctests in the same file.

## Requirements

For the scripts in the folder "pandas analysis", the external libraries pandas and scikit-learn are required.

## Usage

Ensure `insurance.csv` is in the same directory as `phase1.py`, `phase2.py`, or `claims_analysis.py`, then run the Python script:

```bash
python "phase 1\phase1.py"
python "phase 2\phase2.py"
python "pandas analysis\claims_analysis.py"
```
