from trustai.cli import _brief, main


def test_brief_drops_bulky_curves_but_keeps_metrics():
    out = _brief({"m": {"f1_macro": 0.9, "roc_curve": {"fpr": [0, 1], "tpr": [0, 1]}, "confusion_matrix": [[1, 0], [0, 1]]}})
    assert out == {"m": {"f1_macro": 0.9, "confusion_matrix": [[1, 0], [0, 1]]}}


def test_doctor_reports_environment_and_next_step(tmp_path, capsys):
    main(["doctor", "--root", str(tmp_path)])
    out = capsys.readouterr().out
    assert "Environment" in out and "python -m trustai download" in out and "[ ]" in out


def test_doctor_marks_finished_steps(pipeline_root, capsys):
    main(["doctor", "--root", str(pipeline_root)])
    out = capsys.readouterr().out
    assert "[x] Production model selected" in out and "[x] At least one audit run" in out
