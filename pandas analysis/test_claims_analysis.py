import unittest

import claims_analysis
import pandas as pd


class ClaimsAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "age": [30, 40, -1],
            "bmi": [20.0, 30.0, 25.0],
            "children": [0, 2, -1],
            "charges": [1000.00, 60000.00, 2000.00],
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
        self.assertEqual(result["southwest"], 1000.00)
        self.assertEqual(result["southeast"], 60000.00)

    def test_percent_smokers_by_region(self):
        result = claims_analysis.percent_smokers_by_region(self.df)
        self.assertEqual(result["southwest"], 100.00)
        self.assertEqual(result["southeast"], 0.00)

    def test_charges_ranked_by_region(self):
        result = claims_analysis.charges_ranked_by_region(self.df)
        self.assertEqual(result, ["southeast", "northeast", "southwest"])

    def test_ols_coefficient_bmi_and_charges(self):
        df = pd.DataFrame({"bmi": [20.0, 30.0], "charges": [1000.00, 3000.00]})
        self.assertEqual(claims_analysis.ols_coefficient_bmi_and_charges(df), 200.00)

    def test_gamma_regression_coefficient_bmi_and_charges(self):
        df = pd.DataFrame({"bmi": [20.0, 30.0], "charges": [1000.00, 3000.00]})
        coef = claims_analysis.gamma_regression_coefficient_bmi_and_charges(df)
        self.assertIsInstance(coef, float)

if __name__ == "__main__":
    unittest.main()