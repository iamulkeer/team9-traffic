"""Part 2 tests: geometry, counting, infer_video with a fake tracker, MOT metrics, UA-DETRAC converter.

No detector weights, GPU or downloads are needed: tracks are synthetic with known ground truth.
"""

import json

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from cv.calibrate import lane_ids_left_to_right, make_config, sumo_edge_info
from cv.counting import OBS_COLUMNS, TrafficCounter
from cv.geometry import LaneROIs, homography_from_points, to_metres
from cv.mot_metrics import combine, evaluate_sequence

FPS = 25.0
# road rectangle: 2 lanes x 3.5 m = 7 m wide (200 px), 40 m long (400 px); near edge at y = 500
PIXELS = [[100, 500], [300, 500], [300, 100], [100, 100]]


def cam_cfg(**kw):
    cfg = make_config("camtest", "edgeA", PIXELS, n_lanes=2, length_m=40.0, image_size=(400, 600),
                      fps=FPS, start_time="2026-03-02 08:00:00")  # fmt: skip
    cfg.update(kw)
    return cfg


def synthetic_scene(minutes=2, headway_s=6.0, speed_kmh=36.0, lanes=(150, 250)):
    """Cars drive up the image (away from the camera) at a constant speed, one per headway per lane.

    Returns per-frame (xyxy, ids, classes, conf) lists and the number of frames.
    """
    px_per_s = speed_kmh / 3.6 / 0.1  # 0.1 m per pixel along the road
    n_frames = int(minutes * 60 * FPS)
    cars = []  # (id, lane_x, t_spawn, cls)
    tid = 0
    for li, x in enumerate(lanes):
        t = 0.5 * li
        while t < minutes * 60:
            tid += 1
            cars.append((tid, x, t, "bus" if tid % 5 == 0 else "car"))
            t += headway_s
    frames = []
    for f in range(n_frames):
        t = f / FPS
        boxes, ids, cls = [], [], []
        for i, x, t0, c in cars:
            y = 560 - (t - t0) * px_per_s  # bottom of the box
            if t >= t0 and y > 20:
                boxes.append([x - 10, y - 30, x + 10, y])
                ids.append(i)
                cls.append(c)
        frames.append((np.array(boxes, np.float32).reshape(-1, 4), ids, cls, np.ones(len(ids))))
    return frames, n_frames, cars


# ------------------------------------------------------------------ geometry
def test_homography_and_lanes():
    cfg = cam_cfg()
    H = np.asarray(cfg["homography"])
    m = to_metres(np.array(PIXELS, float), H)
    np.testing.assert_allclose(m, [[0, 0], [7, 0], [7, 40], [0, 40]], atol=1e-6)
    np.testing.assert_allclose(to_metres(np.array([[200, 300]]), H), [[3.5, 20.0]], atol=1e-6)
    rois = LaneROIs(cfg["rois"])
    assert rois.lane_ids == ["edgeA_0", "edgeA_1"]
    assert list(rois.assign(np.array([[150, 300], [250, 300], [50, 300], [150, 550]]))) == [
        0,
        1,
        -1,
        -1,
    ]
    H2 = homography_from_points(
        PIXELS + [[200, 300]], [[0, 0], [7, 0], [7, 40], [0, 40], [3.5, 20]]
    )
    np.testing.assert_allclose(H2 / H2[2, 2], H / H[2, 2], atol=1e-6)


# ------------------------------------------------------------------ counting
def test_counter_matches_ground_truth():
    frames, n, cars = synthetic_scene()
    c = TrafficCounter(cam_cfg(), FPS)
    for i, (xyxy, ids, cls, conf) in enumerate(frames):
        c.update(i, xyxy, ids, cls, conf)
    df = c.finalize()
    assert list(df.columns) == OBS_COLUMNS
    assert set(df["lane_id"]) == {"edgeA_0", "edgeA_1", "all"}
    assert len(df) == 2 * 3  # 2 windows x (2 lanes + all)
    assert df["window_start"].iloc[0] == pd.Timestamp("2026-03-02 08:00:00")
    lane = df[df["lane_id"] == "edgeA_0"]
    # 1 car / 6 s -> 10 per minute per lane (+-1 for cars on the window boundary)
    assert lane["count_total"].between(9, 11).all()
    allw = df[df["lane_id"] == "all"]
    entered = sum(1 for _, _, t0, _ in cars if t0 + 0.6 < 120)  # reached the ROI before the end
    assert abs(int(allw["count_total"].sum()) - entered) <= 2
    assert (
        allw["count_total"]
        == df[df["lane_id"] != "all"].groupby("window_start")["count_total"].sum().values
    ).all()
    assert allw["count_bus"].sum() > 0 and allw["count_van"].sum() == 0
    np.testing.assert_allclose(df["speed_kmh"], 36.0, atol=0.5)
    # each car spends 4 s in a 40 m ROI, one every 6 s: 0.667 vehicles -> 16.7 veh/km
    np.testing.assert_allclose(lane["density_veh_km"], 16.7, rtol=0.1)
    assert ((df["occupancy"] > 5) & (df["occupancy"] < 15)).all()  # percent, not a fraction


def test_counter_empty_road_reports_free_flow_and_partial_window():
    cfg = cam_cfg(free_flow_kmh=50.0)
    c = TrafficCounter(cfg, FPS)
    for i in range(int(90 * FPS)):  # 90 s of empty road
        c.update(i, np.zeros((0, 4)), [], [])
    df = c.finalize()
    allw = df[df["lane_id"] == "all"]
    assert len(allw) == 2 and (df["speed_kmh"] == 50.0).all() and (df["count_total"] == 0).all()
    assert (allw["window_end"] - allw["window_start"]).dt.total_seconds().tolist() == [60.0, 30.0]


def test_lane_change_counts_once_in_all():
    c = TrafficCounter(cam_cfg(), FPS)
    for f in range(40):  # one car: lane 0 for 20 frames, then lane 1
        x = 150 if f < 20 else 250
        c.update(f, np.array([[x - 10, 370, x + 10, 400]]), [7], ["van"])
    df = c.finalize()
    assert df.set_index("lane_id").loc["edgeA_0", "count_van"] == 1
    assert df.set_index("lane_id").loc["edgeA_1", "count_van"] == 1
    assert df.set_index("lane_id").loc["all", "count_van"] == 1


# ------------------------------------------------------------------ infer_video (fake tracker)
def test_infer_video_with_fake_tracker(tmp_path):
    frames, _, _ = synthetic_scene(minutes=1.5)
    video = tmp_path / "cam.mp4"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (400, 600))
    for _ in frames:
        vw.write(np.full((600, 400, 3), 90, np.uint8))
    vw.release()
    it = iter(frames)

    from cv import infer_video

    r = infer_video(str(video), cam_cfg(), str(tmp_path / "out"), track_fn=lambda frame: next(it))
    obs = pd.read_parquet(r["cv_obs"])
    assert list(obs.columns) == OBS_COLUMNS
    assert obs[obs["lane_id"] == "all"]["count_total"].sum() > 20
    cap = cv2.VideoCapture(r["annotated_video"])
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == len(frames)
    cap.release()
    assert yaml.safe_load(open(r["camera_config"]))["camera_id"] == "camtest"
    tracks = pd.read_parquet(r["tracks"])
    assert {"track_id", "lane_id", "speed_kmh", "x_m", "y_m"} <= set(tracks.columns)

    from pipeline.run_demo import cv_to_5min

    g = cv_to_5min(obs)  # Part 1 consumes it without errors
    assert {"speed", "flow", "occupancy"} <= set(g.columns) and g["speed"].notna().all()


def test_infer_video_missing_file_raises_filenotfound(tmp_path):
    from cv import infer_video

    with pytest.raises(FileNotFoundError):  # the pipeline falls back to the mock on this
        infer_video(str(tmp_path / "nope.mp4"), cam_cfg(), str(tmp_path))


# ------------------------------------------------------------------ MOT metrics
def _gt_two_tracks(n=20):
    rows = []
    for f in range(1, n + 1):
        rows.append([f, 1, 10 + f, 10, 20, 20])
        rows.append([f, 2, 100 + f, 50, 20, 20])
    return np.array(rows, float)


def test_mot_metrics_perfect_and_switch():
    gt = _gt_two_tracks()
    r = evaluate_sequence(gt, gt.copy())
    assert r["MOTA"] == 1.0 and r["IDF1"] == 1.0 and r["IDSW"] == 0 and r["MT"] == 2
    sw = gt.copy()
    late = sw[:, 0] > 10
    sw[late & (gt[:, 1] == 1), 1] = 2  # ids swap halfway
    sw[late & (gt[:, 1] == 2), 1] = 1
    r = evaluate_sequence(gt, sw)
    assert r["IDSW"] == 2 and r["FP"] == 0 and r["FN"] == 0
    assert r["MOTA"] == pytest.approx(1 - 2 / 40) and r["IDF1"] == pytest.approx(0.5)
    miss = gt[gt[:, 1] == 1]
    r = evaluate_sequence(gt, miss)
    assert r["FN"] == 20 and r["MOTA"] == pytest.approx(0.5) and r["ML"] == 1
    # predictions inside an ignored region are not false positives
    extra = np.vstack([gt, [[1, 9, 300, 300, 10, 10]]])
    assert evaluate_sequence(gt, extra, ignore=[(290, 290, 40, 40)])["FP"] == 0
    assert combine([r, r])["FN"] == 40


# ------------------------------------------------------------------ UA-DETRAC converter
def _fake_detrac(root, seq, subset, n=6):
    img_dir = root / f"Insight-MVT_Annotation_{subset}" / seq
    img_dir.mkdir(parents=True)
    for i in range(1, n + 1):
        cv2.imwrite(str(img_dir / f"img{i:05d}.jpg"), np.full((540, 960, 3), 200, np.uint8))
    frames = "".join(
        f'<frame density="2" num="{i}"><target_list>'
        f'<target id="1"><box left="{100 + i}" top="200" width="80" height="60"/>'
        f'<attribute orientation="0" speed="5" trajectory_length="5" truncation_ratio="0" vehicle_type="car"/></target>'
        f'<target id="2"><box left="900" top="300" width="100" height="90"/>'
        f'<attribute orientation="0" speed="5" trajectory_length="5" truncation_ratio="0" vehicle_type="bus"/></target>'
        f"</target_list></frame>"
        for i in range(1, n + 1)
    )
    xml = (f'<?xml version="1.0"?><sequence name="{seq}"><sequence_attribute camera_state="stable" sence_weather="sunny"/>'
           f'<ignored_region><box left="0" top="0" width="50" height="40"/></ignored_region>{frames}</sequence>')  # fmt: skip
    xml_dir = root / f"DETRAC-{subset}-Annotations-XML"
    xml_dir.mkdir(exist_ok=True)
    (xml_dir / f"{seq}_v3.xml").write_text(xml)


def test_detrac_prepare(tmp_path):
    from cv.detrac import prepare

    raw = tmp_path / "raw"
    for s in ("MVI_00001", "MVI_00002"):
        _fake_detrac(raw, s, "Train")
    _fake_detrac(raw, "MVI_00009", "Test")
    out = tmp_path / "yolo"
    stats = prepare(raw, out, n_val=1, train_stride=2, eval_stride=3, jobs=1)
    assert stats["splits"]["train"]["sequences"] == 1 and stats["splits"]["val"]["sequences"] == 1
    assert stats["splits"]["test"]["sequences"] == 1
    assert stats["splits"]["train"]["images"] == 3  # frames 1, 3, 5 of 6
    data = yaml.safe_load((out / "data.yaml").read_text())
    assert (
        data["names"] == {0: "car", 1: "bus", 2: "van", 3: "others"}
        and data["test"] == "images/test"
    )
    lab = sorted((out / "labels" / "train").glob("*.txt"))[0].read_text().split("\n")
    cls, cx, cy, w, h = map(
        float, lab[1].split()
    )  # bus clipped at the right image border (900+100 > 960)
    assert cls == 1 and cx + w / 2 == pytest.approx(1.0, abs=1e-5)
    img = cv2.imread(str(sorted((out / "images" / "train").glob("*.jpg"))[0]))
    assert abs(int(img[10, 10, 0]) - 114) < 6  # ignored region painted grey
    meta = json.loads(next((out / "mot" / "val").glob("*.json")).read_text())
    assert meta["ignore"] == [[0.0, 0.0, 50.0, 40.0]] and meta["n_frames"] == 6
    gt = np.loadtxt(next((out / "mot" / "val").glob("*.txt")), delimiter=",")
    assert gt.shape == (12, 9)


SUMO_NET = """<net>
  <edge id=":j_0" function="internal"><lane id=":j_0_0" index="0" speed="5" length="3"/></edge>
  <edge id="E1" from="a" to="j" name="28 May">
    <lane id="E1_0" index="0" disallow="pedestrian tram" speed="27.78" length="111.35"/>
    <lane id="E1_1" index="1" disallow="tram" speed="27.78" length="111.35"/>
    <lane id="E1_2" index="2" allow="bicycle" speed="5.00" length="111.35"/>
  </edge>
  <edge id="E2" from="j" to="b"><lane id="E2_0" index="0" speed="13.89" length="223.9"/></edge>
  <connection from="E1" to="E2" fromLane="0" toLane="0" tl="j" linkIndex="0"/>
  <connection from="E2" to="E1" fromLane="0" toLane="0"/>
</net>
"""


def test_sumo_edge_info_and_lane_order(tmp_path):
    net = tmp_path / "baku.net.xml"
    net.write_text(SUMO_NET, encoding="utf-8")
    e1 = sumo_edge_info(str(net), "E1")
    assert e1["lane_ids"] == ["E1_0", "E1_1"]  # bicycle-only lane dropped
    assert e1["free_flow_kmh"] == pytest.approx(100.0)
    assert e1["is_sensor"] and e1["det_length_m"] == pytest.approx(110.35)
    e2 = sumo_edge_info(str(net), "E2")
    assert not e2["is_sensor"] and e2["det_length_m"] == 150.0
    with pytest.raises(KeyError):
        sumo_edge_info(str(net), "nope")
    # headlights: rightmost lane (_0) is image-left; rear lights: image-right
    assert lane_ids_left_to_right(e1["lane_ids"], "toward") == ["E1_0", "E1_1"]
    assert lane_ids_left_to_right(e1["lane_ids"], "away") == ["E1_1", "E1_0"]
    px = [[100, 400], [500, 400], [380, 100], [220, 100]]
    cfg = make_config("cam", "E1", px, 2, 60, (640, 480), lane_ids=["E1_1", "E1_0"],
                      free_flow_kmh=e1["free_flow_kmh"])  # fmt: skip
    assert [r["lane_id"] for r in cfg["rois"]] == ["E1_1", "E1_0"]
    assert cfg["free_flow_kmh"] == pytest.approx(100.0)


def test_zenodo_unpack_and_prepare(tmp_path):
    """Zenodo mirror layout (flat names, YOLO labels, val = official test) -> prepare without XML."""
    import zipfile

    from cv.detrac import prepare, unpack_zenodo

    img = cv2.imencode(".jpg", np.full((540, 960, 3), 80, np.uint8))[1].tobytes()
    zp = tmp_path / "UA-DETRAC.zip"
    with zipfile.ZipFile(zp, "w") as z:
        for sub, seqs in (("train", ["MVI_00001", "MVI_00002"]), ("val", ["MVI_00009"])):
            for s in seqs:
                for k in range(1, 5):
                    z.writestr(f"UA-DETRAC/images/{sub}/{s}__img{k:05d}.jpg", img)
                    z.writestr(f"UA-DETRAC/labels/{sub}/{s}__img{k:05d}.txt",
                               "0 0.5 0.5 0.1 0.1\n1 0.2 0.3 0.2 0.2\n")  # fmt: skip
    raw = tmp_path / "raw"
    n = unpack_zenodo(zp, raw)
    assert n == {"images/train": 8, "labels/train": 8, "images/test": 4, "labels/test": 4}
    assert (raw / "DETRAC-test-data" / "MVI_00009" / "img00004.jpg").exists()
    out = tmp_path / "yolo"
    stats = prepare(raw, out, n_val=1, train_stride=2, eval_stride=1, jobs=1)
    assert [stats["splits"][s]["sequences"] for s in ("train", "val", "test")] == [1, 1, 1]
    assert stats["splits"]["test"]["images"] == 4 and stats["splits"]["train"]["images"] == 2
    assert stats["splits"]["test"]["boxes"] == {"car": 4, "bus": 4}
    lab = (out / "labels" / "test" / "MVI_00009_img00001.txt").read_text().split("\n")
    assert lab[0].split() == ["0", "0.500000", "0.500000", "0.100000", "0.100000"]
    assert not (out / "mot").exists()  # no track ids without the official XML
