from app.analyzer import Box, analyze


def test_empty_image_no_tree_no_toys():
    report = analyze([], (640, 480), tree_id=0, toy_id=1)
    assert report["toys_on_tree"] == 0
    assert report["tree_detected"] is False
    assert report["risk_level"] == "no_toys"


def test_balanced_tree_with_toys():
    tree = Box(100, 50, 500, 650, 0.95, cls=0)
    toys = [
        Box(200, 120, 240, 160, 0.9, cls=1),
        Box(280, 180, 320, 220, 0.9, cls=1),
        Box(150, 420, 200, 470, 0.9, cls=1),
        Box(300, 450, 350, 500, 0.9, cls=1),
    ]
    report = analyze([tree, *toys], (640, 700), tree_id=0, toy_id=1)
    assert report["tree_detected"] is True
    assert report["toys_on_tree"] == 4
    assert report["density_bbox_percent"] > 0
    assert report["density_crown_percent"] > report["density_bbox_percent"]