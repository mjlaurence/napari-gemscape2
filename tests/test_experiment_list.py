"""The experiment list: each folder loaded keeps its bundles in its own results/."""

import numpy as np
import pytest
import tifffile

pytest.importorskip("pytestqt")


def _folder(root, name):
    folder = root / name
    folder.mkdir()
    tifffile.imwrite(folder / f"{name}_movie.tif", np.zeros((3, 16, 16), np.uint16))
    return folder


class _Drop:
    """What `dropEvent` reads off a drag of one folder from the file browser."""

    def __init__(self, folder):
        from qtpy.QtCore import QMimeData, QUrl

        self._mime = QMimeData()
        self._mime.setUrls([QUrl.fromLocalFile(str(folder))])

    def mimeData(self):
        return self._mime


@pytest.mark.parametrize("onto", ["list", "widget"])
def test_each_folder_keeps_its_own_results(qtbot, tmp_path, onto):
    from napari.components import ViewerModel

    from napari_gemscape2.widgets.experiment_list import ExperimentListWidget

    widget = ExperimentListWidget(ViewerModel())
    qtbot.addWidget(widget)
    view = widget.list_view
    first, second = _folder(tmp_path, "first"), _folder(tmp_path, "second")
    view.load_folder(first)
    for folder in (second, first):
        (view if onto == "list" else widget).dropEvent(_Drop(folder))
        assert view.results_root == folder / "results"
        assert [item.entry.result_dir.parent for item in view.items()] == [folder / "results"]


def test_the_regions_dropdown_and_napari_layer_list_agree(qtbot):
    """Picking a layer in the regions dropdown selects it in napari, ready to paint (napari paints on the layer
    selected in its own list); selecting a Labels layer in napari's list picks it in the dropdown."""
    from napari.components import ViewerModel

    from napari_gemscape2.widgets.experiment_list import ExperimentListWidget

    viewer = ViewerModel()
    viewer.add_image(np.zeros((3, 32, 32)), name="movie")
    widget = ExperimentListWidget(viewer)
    qtbot.addWidget(widget)
    panel = widget.params_panel.regions_panel
    panel.new_layer_button.click()
    first = widget._regions_layer
    panel.new_layer_button.click()
    second = widget._regions_layer
    assert first is not second and viewer.layers.selection.active is second
    # Back to the first in the dropdown: napari follows, with the brush on.
    first.mode = "pan_zoom"
    panel.layer_picker.setCurrentText(first.name)
    assert widget._regions_layer is first and viewer.layers.selection.active is first and first.mode == "paint"
    # The other way: selected in napari's list, picked in the dropdown.
    viewer.layers.selection.active = second
    assert widget._regions_layer is second and panel.layer_picker.currentText() == second.name
    assert panel.layer() is second
    # Selecting an image layer leaves the regions layer as it was.
    viewer.layers.selection.active = viewer.layers["movie"]
    assert widget._regions_layer is second


def test_regions_are_never_painted_red(qtbot):
    from napari.components import ViewerModel

    from napari_gemscape2.viewer import REGION_COLORS, add_regions_layer

    layer = add_regions_layer(ViewerModel(), np.zeros((8, 8), dtype=np.uint16))
    colors = np.asarray(layer.colormap.map(np.arange(0, 2 * len(REGION_COLORS) + 1)))
    assert colors[0, 3] == 0  # background transparent
    np.testing.assert_allclose(colors[1, :3], REGION_COLORS[0], atol=1e-3)  # label 1 green
    r, g, b = colors[1:, 0], colors[1:, 1], colors[1:, 2]
    assert not np.any((r > 0.6) & (g < 0.5) & (b < 0.5))  # nothing red or orange


def test_a_saved_bundles_settings_go_back_on_the_detect_and_track_tabs(qtbot):
    import spotsolve

    from napari_gemscape2.pipeline import flag_names
    from napari_gemscape2.widgets.params_panel import PipelineParamsWidget

    panel = PipelineParamsWidget()
    qtbot.addWidget(panel)
    panel.set_stack_shape((200, 64, 64))
    flags = int(spotsolve.FitFlag.EDGE)
    manifest = {"params": dict(
        sigma_px=1.7, detector="single", camera_kwargs=dict(offset=90.0, gain=2.5), gain_source="given",
        detect_kwargs=dict(p_real=0.9, width=[0.8, 1.6], motion_blur=True), frame_range=[10, 50],
        min_track_length=4, search_radius_px=7.0, search_radius_source="given", switch_cost=3.0,
        exclude_flags=flag_names(flags),
    )}
    panel.set_run_settings(manifest)
    assert panel.get_sigma() == pytest.approx(1.7) and panel.get_detector() == "single"
    assert panel.get_camera_kwargs() == dict(offset=90.0, gain=2.5)
    assert panel.get_detect_kwargs() == dict(p_real=pytest.approx(0.9), width=(0.8, 1.6), motion_blur=True)
    assert panel.get_frame_range() == (10, 50)
    assert panel.get_min_track_length() == 4 and panel.get_search_radius() == pytest.approx(7.0)
    assert panel.get_switch_cost() == pytest.approx(3.0) and panel.get_exclude_flags() == flags

    # What was read off the movie at the run goes back to "auto"; a whole-movie run to "0 to last".
    manifest["params"].update(gain_source="estimated", search_radius_source="movie", frame_range=[0, 200])
    panel.set_run_settings(manifest)
    assert panel.get_camera_kwargs()["gain"] is None and panel.get_search_radius() is None
    assert panel.get_frame_range() is None
    # An older bundle that records less leaves the rest as it is.
    panel.set_run_settings({"params": dict(sigma_px=1.2)})
    assert panel.get_sigma() == pytest.approx(1.2) and panel.get_min_track_length() == 4
