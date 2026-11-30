import importlib.util
from pathlib import Path
import unittest

SCRIPT = Path(__file__).parents[1] / "scripts" / "prepare_visdrone.py"
SPEC = importlib.util.spec_from_file_location("prepare_visdrone", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class AnnotationConversionTests(unittest.TestCase):
    def test_known_class_maps_to_zero_based_yolo_id(self):
        result = MODULE.convert_annotation("10,20,30,40,1,1,0,0", 100, 100)
        self.assertEqual(result, "0 0.25000000 0.40000000 0.30000000 0.40000000")

    def test_ignored_and_other_categories_are_excluded(self):
        self.assertIsNone(MODULE.convert_annotation("0,0,10,10,0,1,0,0", 100, 100))
        self.assertIsNone(MODULE.convert_annotation("0,0,10,10,1,11,0,0", 100, 100))

    def test_box_is_clipped_to_image(self):
        result = MODULE.convert_annotation("90,90,30,30,1,4,0,0", 100, 100)
        self.assertEqual(result, "3 0.95000000 0.95000000 0.10000000 0.10000000")


if __name__ == "__main__":
    unittest.main()
