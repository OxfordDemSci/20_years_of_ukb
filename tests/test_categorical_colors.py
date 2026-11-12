"""D56: palette subsets follow one order — navy, red, cream, then the lighter shades."""
import pytest

from utils import shared_style as S


def test_categorical_order_prefixes():
    assert S.categorical_colors(2) == S.palette("navy", "red")
    assert S.categorical_colors(3) == S.palette("navy", "red", "cream")
    assert S.categorical_colors(7) == S.palette(*S.CATEGORICAL_ORDER)
    assert sorted(S.categorical_colors(7)) == sorted(S.PALETTE)


def test_categorical_colors_rejects_more_than_the_palette():
    with pytest.raises(ValueError):
        S.categorical_colors(8)


def test_extended_palette_uses_the_order_up_to_seven():
    style = {"colors": S.PALETTE}
    assert S.extended_palette(4, style) == S.categorical_colors(4)


def test_extended_palette_blends_unchanged_beyond_seven():
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("brand", S.PALETTE, N=256)
    assert S.extended_palette(9, {"colors": S.PALETTE}) == [cmap(i / 8) for i in range(9)]


def test_role_indices_still_address_the_unchanged_palette():
    assert S.PALETTE[0] == S.palette("red")
    assert S.PALETTE[5] == S.palette("navy")
