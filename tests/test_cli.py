from pathlib import Path

import numpy as np
from PIL import Image

from histeq.cli import main

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_default_run_writes_images_and_figures(tmp_path, capsys):
    assert main([str(EXAMPLES / "chelsea.png"), "-o", str(tmp_path)]) == 0
    for name in ("gray.png", "equalized.png", "comparison.png", "cdf.png"):
        assert (tmp_path / name).is_file(), name
    out = capsys.readouterr().out
    assert "Before:" in out and "After :" in out


def test_all_options(tmp_path):
    code = main([
        str(EXAMPLES / "chelsea.png"), "-o", str(tmp_path),
        "--color", "--clahe", "--clip-limit", "3", "--tiles", "4", "4",
        "--match", str(EXAMPLES / "coffee.png"),
    ])
    assert code == 0
    for name in ("clahe.png", "matched.png", "color_equalized.png", "color_per_channel.png",
                 "clahe_comparison.png", "matching_comparison.png", "color_comparison.png"):
        assert (tmp_path / name).is_file(), name


def test_no_plots(tmp_path):
    assert main([str(EXAMPLES / "camera.png"), "-o", str(tmp_path), "--no-plots"]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["equalized.png", "gray.png"]


def test_output_image_is_equalized(tmp_path):
    main([str(EXAMPLES / "camera.png"), "-o", str(tmp_path), "--no-plots"])
    out = np.asarray(Image.open(tmp_path / "equalized.png"))
    assert out.min() == 0 and out.max() == 255


def test_reference_method_from_cli(tmp_path):
    small = tmp_path / "small.png"
    Image.open(EXAMPLES / "camera.png").resize((40, 40)).save(small)
    assert main([str(small), "-o", str(tmp_path / "out"), "--method", "reference", "--no-plots"]) == 0


def test_missing_file_gives_clean_error(tmp_path, capsys):
    assert main([str(tmp_path / "nope.png"), "-o", str(tmp_path)]) == 1
    assert "not found" in capsys.readouterr().err


def test_non_image_file_gives_clean_error(tmp_path, capsys):
    bad = tmp_path / "notes.txt"
    bad.write_text("not an image")
    assert main([str(bad), "-o", str(tmp_path / "out")]) == 1
    assert "not a readable image" in capsys.readouterr().err


def test_folder_as_input_gives_clean_error(tmp_path, capsys):
    assert main([str(tmp_path), "-o", str(tmp_path / "out")]) == 1
    assert "folder" in capsys.readouterr().err


def test_bad_clahe_settings_give_clean_errors(tmp_path, capsys):
    img = str(EXAMPLES / "camera.png")
    assert main([img, "-o", str(tmp_path), "--clahe", "--tiles", "0", "4"]) == 1
    assert main([img, "-o", str(tmp_path), "--clahe", "--clip-limit", "-1"]) == 1
    err = capsys.readouterr().err
    assert "--tiles" in err and "--clip-limit" in err
