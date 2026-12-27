import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import claims_analysis


class ClaimsAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "age": [30, 40, -1],
            "bmi": [20.0, 30.0, 25.0],
            "children": [0, 2, -1],
            "charges": [1000.0, 60000.0, 2000.0],
            "smoker": [True, False, True],
            "region": ["southwest", "southeast", "northeast"],
        })

    def test_remove_illogical_data(self):
        result = claims_analysis.remove_illogical_data(self.df)
        self.assertEqual(len(result), 2)
        self.assertEqual(result["age"].tolist(), [30, 40])

    def test_percent_high_claims(self):
        self.assertEqual(claims_analysis.percent_high_claims(self.df), 33.33)

    def test_average_charges_by_region(self):
        result = claims_analysis.average_charges_by_region(self.df)
        self.assertEqual(result["southwest"], 1000.0)
        self.assertEqual(result["southeast"], 60000.0)

    def test_percent_smokers_by_region(self):
        result = claims_analysis.percent_smokers_by_region(self.df)
        self.assertEqual(result["southwest"], 100.0)
        self.assertEqual(result["southeast"], 0.0)

    def test_charges_ranked_by_region(self):
        result = claims_analysis.charges_ranked_by_region(self.df)
        self.assertEqual(result, ["southeast", "northeast", "southwest"])

    def test_ols_slope(self):
        df = pd.DataFrame({"bmi": [20.0, 30.0], "charges": [1000.0, 3000.0]})
        self.assertEqual(claims_analysis.ols_coefficient_bmi_and_charges(df), 200.0)


if __name__ == "__main__":
    unittest.main()