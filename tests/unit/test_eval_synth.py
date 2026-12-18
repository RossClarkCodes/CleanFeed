"""Synthetic generator: determinism, mask consistency and that each scenario contains what it claims."""

from __future__ import annotations

import functools
import hashlib

import numpy as np
import pytest

from cleanfeed_eval.synth import (
    FG_ALPHA_THRESHOLD,
    SCENARIOS,
    THIN_KINDS,
    AdSet,
    SyntheticBroadcast,
    allocate_shot_lengths,
    get_world,
    scenario_names,
)

SIZE = (320, 180)


@functools.cache
def frames(name: str, n: int | None = 40, size: tuple[int, int] = SIZE, seed: int = 0):
    return SyntheticBroadcast(name, size, n, seed).frames()


def _digest(fr) -> str:
    h = hashlib.sha1()
    for a in (fr.frame_ads, fr.frame_clean, fr.board_mask, fr.ad_mask, fr.fg_mask, fr.fg_instances):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def test_scenario_catalogue():
    expected = {"static", "slow_pan", "fast_pan", "zoom", "cuts", "ad_rotation", "animated_ads", "board_battle",
                "white_jerseys", "thin_objects", "closeup_only", "mixed"}
    assert expected <= set(scenario_names())


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_frame_invariants(name):
    seq = frames(name)
    assert len(seq) == 40
    W, H = SIZE
    prev = None
    for fr in seq:
        assert fr.frame_ads.shape == (H, W, 3) and fr.frame_ads.dtype == np.uint8
        assert fr.frame_clean.shape == (H, W, 3) and fr.frame_clean.dtype == np.uint8
        for m in (fr.board_mask, fr.ad_mask, fr.fg_mask):
            assert m.shape == (H, W) and m.dtype == np.uint8
            assert set(np.unique(m).tolist()) <= {0, 255}
        ad, board, fg = fr.ad_mask > 0, fr.board_mask > 0, fr.fg_mask > 0
        # clean and ad renders are identical outside the ad mask
        assert np.array_equal(fr.frame_ads[~ad], fr.frame_clean[~ad])
        # ads live on the board face
        assert not np.any(ad & ~board)
        # fg mask is exactly the alpha threshold; instances only on fg pixels and all described
        assert np.array_equal(fg, fr.fg_alpha > FG_ALPHA_THRESHOLD)
        inst = fr.fg_instances
        assert not np.any((inst > 0) & ~fg)
        assert set(np.unique(inst).tolist()) - {0} == set(fr.objects)
        for oid, obj in fr.objects.items():
            assert obj.id == oid and obj.thin == (obj.kind in THIN_KINDS)
        if fr.shot_type == "closeup":
            assert not board.any() and not ad.any()
            assert np.array_equal(fr.frame_ads, fr.frame_clean)
            assert fr.homography is None
        else:
            assert board.any()
            assert fr.homography is not None and fr.homography.shape == (3, 3)
        # sequencing
        if prev is None:
            assert fr.index == 0 and fr.frame_in_shot == 0 and not fr.is_cut
        else:
            assert fr.index == prev.index + 1
            new_shot = fr.shot_id != prev.shot_id
            assert fr.is_cut == new_shot
            assert fr.frame_in_shot == (0 if new_shot else prev.frame_in_shot + 1)
        prev = fr


def test_wide_frames_have_visible_ads():
    for name in ("static", "slow_pan", "board_battle", "white_jerseys"):
        for fr in frames(name):
            vis_ad = (fr.ad_mask > 0) & (fr.fg_mask == 0)
            assert vis_ad.sum() > 200, (name, fr.index)


def test_deterministic_same_seed_and_varies_with_seed():
    a = [_digest(f) for f in SyntheticBroadcast("mixed", SIZE, 30, seed=3)]
    b = [_digest(f) for f in SyntheticBroadcast("mixed", SIZE, 30, seed=3)]
    c = [_digest(f) for f in SyntheticBroadcast("mixed", SIZE, 30, seed=4)]
    assert a == b
    assert a != c


@pytest.mark.parametrize("n", [1, 14, 37, 123, 600, 900])
def test_allocate_shot_lengths_exact(n):
    for sc in SCENARIOS.values():
        lens = allocate_shot_lengths(sc, n)
        assert sum(lens) == n
        assert all(x > 0 for x in lens)
        assert len(lens) <= len(sc.shots)


def test_default_length_and_override():
    assert len(SyntheticBroadcast("mixed", SIZE)) == SCENARIOS["mixed"].default_frames == 600
    seq = SyntheticBroadcast("cuts", SIZE, 123)
    assert len(seq) == 123 and sum(1 for _ in seq) == 123


def test_cuts_include_wide_to_wide_and_wide_to_closeup():
    seq = frames("cuts", None)
    kinds = [(f.shot_type, f.meta["shot_kind"]) for f in seq if f.frame_in_shot == 0]
    types = [k[0] for k in kinds]
    assert types[:2] == ["wide", "wide"]
    assert {"closeup_player", "closeup_crowd"} <= {k[1] for k in kinds}
    # the second wide shot is somewhere else: its first frame differs a lot from the last frame before it
    last_a = next(f for f in seq if f.shot_id == 0 and f.frame_in_shot == SCENARIOS["cuts"].shots[0].frames - 1)
    first_b = next(f for f in seq if f.shot_id == 1 and f.frame_in_shot == 0)
    iou = ((last_a.board_mask > 0) & (first_b.board_mask > 0)).sum() / max(
        1, ((last_a.board_mask > 0) | (first_b.board_mask > 0)).sum())
    assert iou < 0.5


def test_ad_rotation_changes_every_ad():
    seq = SyntheticBroadcast("ad_rotation", SIZE, 40)
    assert seq.rotation_frames == [20]
    fr = seq.frames()
    assert fr[19].meta["ad_set"] == 0 and fr[20].meta["ad_set"] == 1
    w = get_world(*SIZE, 0)
    a, b = seq._adset(0), seq._adset(1)
    assert [p.u0 for p in a.panels] != [p.u0 for p in b.panels] or [p.word for p in a.panels] != [
        p.word for p in b.panels]
    assert not np.array_equal(a.texture(0), b.texture(0))
    assert w.clean_tex.shape == a.texture(0).shape
    # the clean render is unaffected by the rotation (camera pans slowly; compare ad-region change)
    d_rot = np.mean(fr[20].frame_ads.astype(int) != fr[19].frame_ads.astype(int))
    d_norm = np.mean(fr[19].frame_ads.astype(int) != fr[18].frame_ads.astype(int))
    assert d_rot > d_norm


def test_animated_ads_change_over_time_clean_does_not():
    w = get_world(*SIZE, 0)
    s = AdSet(w, np.random.default_rng(5), animated=True)
    assert len(s.animated) >= 2
    assert {p.anim for p in s.animated} <= {"scroll", "cycle"}
    assert not np.array_equal(s.texture(0), s.texture(9))
    st = AdSet(w, np.random.default_rng(5), animated=False)
    assert st.texture(0) is st.texture(9)


def test_fast_pan_has_motion_blur():
    seq = frames("fast_pan", 60)
    pans = [abs(f.meta["pan_px_per_frame"]) for f in seq]
    assert max(pans) > 10
    assert any(f.meta["blur_len"] >= 5 for f in seq)


def test_zoom_changes_scale():
    seq = frames("zoom", 60)
    zs = [f.meta["camera"][2] for f in seq]
    assert max(zs) / min(zs) > 1.8


def _kinds(seq):
    out = {}
    for f in seq:
        for o in f.objects.values():
            out[o.kind] = out.get(o.kind, 0) + 1
    return out


def test_thin_objects_cross_board_face():
    seq = frames("thin_objects", 40)
    kinds = _kinds(seq)
    assert {"stick", "puck", "glass_stanchion"} <= set(kinds)
    thin_on_board = 0
    for f in seq:
        ids = [k for k, o in f.objects.items() if o.thin]
        thin_on_board += int((np.isin(f.fg_instances, ids) & (f.board_mask > 0)).sum())
    assert thin_on_board > 500


def test_board_battle_occludes_board_and_has_net():
    seq = frames("board_battle", 40)
    assert "net" in _kinds(seq)
    occ = np.mean([((f.fg_mask > 0) & (f.board_mask > 0)).sum() / max(1, (f.board_mask > 0).sum()) for f in seq])
    assert occ > 0.04
    # semi-transparent foreground (net mesh, AA edges) over ads exists
    semi = sum(int(((f.fg_alpha > 0.02) & (f.fg_alpha < 0.9) & (f.ad_mask > 0)).sum()) for f in seq)
    assert semi > 50


def test_white_jerseys_over_white_boards():
    seq = frames("white_jerseys", 40)
    n = 0
    for f in seq:
        m = (f.fg_mask > 0) & (f.board_mask > 0)
        n += int((f.frame_ads[m].min(axis=1) > 200).sum())
    assert n > 300


def test_any_resolution_full_hd():
    fr = next(iter(SyntheticBroadcast("static", (1920, 1080), 2)))
    assert fr.frame_ads.shape == (1080, 1920, 3)
    assert (fr.ad_mask > 0).sum() > 5000
    assert np.array_equal(fr.frame_ads[fr.ad_mask == 0], fr.frame_clean[fr.ad_mask == 0])


def test_board_curves_and_varies_in_height():
    w = get_world(*SIZE, 0)
    assert np.ptp(w.top) > 0.15 * w.Hw
    assert w.hgt.max() / w.hgt.min() > 2.0


def test_invalid_inputs():
    with pytest.raises(KeyError):
        SyntheticBroadcast("nope", SIZE)
    with pytest.raises(ValueError):
        SyntheticBroadcast("static", (32, 18))
    with pytest.raises(ValueError):
        allocate_shot_lengths(SCENARIOS["static"], 0)
