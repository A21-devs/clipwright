from clipwright.scenes import parse_scores


def test_parse_scores():
    stderr = (
        "[Parsed_metadata_3 @ 000001] frame:0    pts:0       pts_time:0\n"
        "[Parsed_metadata_3 @ 000001] lavfi.scene_score=0.000000\n"
        "frame=  10 fps=0.0 q=-0.0 size=N/A\n"
        "[Parsed_metadata_3 @ 000001] frame:11   pts:55000   pts_time:2.2\n"
        "[Parsed_metadata_3 @ 000001] lavfi.scene_score=0.612000\n"
        "[Parsed_metadata_3 @ 000001] frame:12   pts:60000   pts_time:2.4\n"
        "[Parsed_metadata_3 @ 000001] lavfi.scene_score=0.350000\n"  # not above the threshold
    )
    assert parse_scores(stderr, 0.35) == [2.2]
    assert parse_scores(stderr, 0.3) == [2.2, 2.4]


def test_parse_scores_ignores_other_lines():
    assert parse_scores("Input #0, mov,mp4\n  Duration: 00:14:00.00, pts_time:99\n", 0.0) == []
    # a score with no frame line before it isn't given a time
    assert parse_scores("[Parsed_metadata_3 @ 1] lavfi.scene_score=0.9\n", 0.35) == []
