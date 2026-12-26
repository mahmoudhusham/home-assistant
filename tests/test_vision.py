from app.vision.detector import canonical_care, group_boxes, iou
from app.vision.draw import annotate
from tests.conftest import fact, png


def test_iou():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0


def test_overlapping_boxes_of_different_classes_compete():
    g = group_boxes([([0, 0, 10, 10], "40C", 0.8), ([1, 1, 10, 10], "30C", 0.7), ([50, 50, 60, 60], "do_not_bleach", 0.9)], 0.55)
    assert len(g) == 2
    comp = next(x for x in g if x.candidates[0][0] == "40C")
    assert comp.candidates == [("40C", 0.8), ("30C", 0.7)]


def test_dataset_class_mapping():
    assert canonical_care("Do Not Bleach") == "do_not_bleach"
    assert canonical_care("wash_30") == "30C"
    assert canonical_care("40C") == "40C"
    assert canonical_care("unicorn") is None


def test_annotate_returns_png():
    d = fact("wash", "40C", src="yolo", conf=0.5, needs=True, box=[10, 10, 50, 50])
    assert annotate(png(), [d]).startswith("iVBOR")


def test_real_dataset_names_map_including_do_not_classes():
    """Names from decodelaundrysymbols / laundry-coach that the first training run dropped."""
    expect = {"DN_wash": "do_not_wash", "DN_bleach": "do_not_bleach", "DN_bleah": "do_not_bleach",
              "DN_tumble_dry": "do_not_tumble", "DN_iron": "do_not_iron", "DN_dry_clean": "do_not_dry_clean",
              "70C": "60C", "90C": "60C", "machine_wash_delicate": "very_gentle",
              "machine_wash_permanent_press": "gentle", "tumble_dry_no_heat": "tumble_low",
              "dry_clean_petrol_only": "dry_clean", "bleach_color": "non_chlorine"}
    assert {k: canonical_care(k) for k in expect} == expect
    assert canonical_care("line_dry") is None and canonical_care("ER_12") is None
