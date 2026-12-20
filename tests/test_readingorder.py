"""Reading order of an Urdu page: right column first, headlines before the columns below them."""

from pkocr.readingorder import book_order, reading_order, same_line


def column(x0, x1, y0, n, step=40, height=36):
    return [(x0, y0 + k * step, x1, y0 + k * step + height) for k in range(n)]


def flat(boxes):
    return [boxes[i] for part in reading_order(boxes) for i in part]


def test_columns_right_to_left_even_when_their_lines_are_level():
    left, right = column(0, 400, 100, 5), column(450, 850, 100, 5)
    assert flat(left + right) == right + left


def test_headline_across_the_columns_comes_first_and_splits_the_page():
    top, left, right = (0, 0, 850, 80), column(0, 400, 100, 4), column(450, 850, 100, 4)
    middle, left2, right2 = (0, 300, 850, 360), column(0, 400, 380, 3), column(450, 850, 380, 3)
    boxes = left2 + [middle] + right + left + [top] + right2
    assert flat(boxes) == [top] + right + left + [middle] + right2 + left2


def test_one_column_with_short_and_slightly_overlapping_lines():
    boxes = [(300, 0, 800, 50), (600, 40, 800, 90), (20, 80, 800, 130)]
    assert flat(boxes[::-1]) == boxes
    assert len(reading_order(boxes)) == 1


def test_pieces_of_one_line():
    assert same_line((500, 0, 800, 40), (200, 2, 480, 42))
    assert not same_line((500, 0, 800, 40), (200, 50, 480, 90))
    assert reading_order([]) == []


def test_book_page_with_a_cut_line_a_short_line_and_the_facing_page():
    full = column(100, 800, 0, 6, step=50, height=45)
    right, left = (500, 300, 800, 345), (100, 303, 490, 348)  # one line in two pieces
    short, facing = (700, 350, 800, 395), (0, 120, 60, 165)
    boxes = [facing, short, left, *full, right]
    parts = book_order(boxes)
    assert [[boxes[i] for i in p] for p in parts] == [[*full, right, left, short]]


def test_book_page_with_two_columns():
    left, right = column(0, 400, 10, 5), column(430, 850, 0, 5)
    boxes = left + right
    assert [boxes[i] for p in book_order(boxes) for i in p] == right + left
