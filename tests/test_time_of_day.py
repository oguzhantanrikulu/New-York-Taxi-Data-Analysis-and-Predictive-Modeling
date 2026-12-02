import unittest

from reconstruction.time_of_day import classify_hour, count_periods


class TimeOfDayTests(unittest.TestCase):
    def test_boundaries(self):
        expected = {0: "night", 5: "night", 6: "day", 17: "day", 18: "night", 23: "night"}
        for hour, period in expected.items():
            with self.subTest(hour=hour):
                self.assertEqual(classify_hour(hour), period)

    def test_exhaustive_disjoint_partition(self):
        day = {hour for hour in range(24) if classify_hour(hour) == "day"}
        night = {hour for hour in range(24) if classify_hour(hour) == "night"}
        self.assertEqual(day, set(range(6, 18)))
        self.assertEqual(night, set(range(6)) | set(range(18, 24)))
        self.assertFalse(day & night)
        self.assertEqual(day | night, set(range(24)))

    def test_counts_preserve_multiplicity_and_empty_input(self):
        hours = [0, 6, 6, 17, 18, 23]
        counts = count_periods(iter(hours))
        self.assertEqual(counts, {"day": 3, "night": 3})
        self.assertEqual(sum(counts.values()), len(hours))
        self.assertEqual(count_periods([]), {"day": 0, "night": 0})

    def test_invalid_hours_are_rejected(self):
        for hour in [-1, 24, 100, 6.0, 6.5, "6", None, True, False, float("nan")]:
            with self.subTest(hour=hour), self.assertRaises(ValueError):
                classify_hour(hour)
        with self.assertRaises(ValueError):
            count_periods([6, 24])


if __name__ == "__main__":
    unittest.main()
