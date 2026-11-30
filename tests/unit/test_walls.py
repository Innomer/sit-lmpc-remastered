import numpy as np

from sit_lmpc.track.walls import WallCheck, cleaned


def track_file(tmp_path, right=0.8, left=0.6, noisy=None):
    angles = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    xy = np.column_stack((10 * np.cos(angles), 10 * np.sin(angles)))
    widths = np.column_stack((np.full(400, right), np.full(400, left)))
    if noisy is not None:
        widths[noisy] = 0.0
    path = tmp_path / "t_centerline.csv"
    np.savetxt(path, np.column_stack((xy, widths)), delimiter=",", header="x, y, right, left")
    return path


def test_contact_only_past_the_measured_wall(tmp_path):
    corners = np.array([[0.28, 0.15], [0.28, -0.15], [-0.3, 0.15], [-0.3, -0.15]])
    check = WallCheck(track_file(tmp_path), corners)
    assert not check.contact(5.0, 0.0, 0.0)
    assert not check.contact(5.0, 0.44, 0.0)
    assert check.contact(5.0, 0.46, 0.0)
    assert not check.contact(5.0, -0.64, 0.0)
    assert check.contact(5.0, -0.66, 0.0)
    assert WallCheck(track_file(tmp_path), corners, margin=0.05).contact(5.0, 0.41, 0.0)


def test_noisy_widths_take_the_local_median():
    s = np.arange(0.0, 20.0, 0.1)
    widths = np.full(len(s), 0.7)
    widths[50:53] = 0.0
    fixed = cleaned(widths, s, 1.0, 0.3, 20.0)
    assert np.allclose(fixed, 0.7)


def test_map_contact_on_the_occupancy_map(tmp_path):
    from PIL import Image

    from sit_lmpc.track.walls import MapContact

    image = np.full((100, 100), 254, np.uint8)
    image[:, 60:] = 0
    Image.fromarray(image).save(tmp_path / "m.png")
    (tmp_path / "m.yaml").write_text("image: m.png\nresolution: 0.05\norigin: [0.0, 0.0, 0.0]\nnegate: 0\n"
                                     "occupied_thresh: 0.65\nfree_thresh: 0.196\n")
    corners = np.array([[0.28, 0.15], [0.28, -0.15], [-0.3, 0.15], [-0.3, -0.15]])
    check = MapContact(tmp_path / "m.yaml", corners)
    assert not check.contact(2.0, 2.5, 0.0)
    assert check.contact(2.75, 2.5, 0.0)
    assert MapContact(tmp_path / "m.yaml", corners, margin=0.3).contact(2.5, 2.5, 0.0)
