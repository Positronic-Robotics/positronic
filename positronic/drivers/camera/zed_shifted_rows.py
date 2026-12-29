"""Find a frame of a ZED stereo camera whose rows are shifted from some row down to its end.

The camera sends both raw eyes side by side over USB. A frame can lose whole blocks of its data with no error. The rows
above the loss are then good, and the rows below it are shifted. The left eye alone shows the shift, so the check reads
the left half of a raw frame, or the unrectified left view of the ZED SDK.
"""

import numpy as np

# A block of 1,024 bytes holds 512 pixels of YUYV. At 1280x720 a row of both eyes is 5 blocks, so each loss of 1 to 4
# blocks shifts the left eye by 1 or 2 blocks to one side.
BLOCK_PX = 512
# The check samples these last rows, so it misses a shift that starts in them. Fewer rows drop more good frames.
LAST_ROWS, ROW_STEP, COLUMN_STEP = 64, 8, 4
# The rows are shifted where a shift cuts their mean difference from the frame before to less than MAX_RATIO of the
# difference in place, and by more than MIN_GAIN grey levels of 0 to 255. After a fast motion or a change of the light
# a shift seldom does that. The noise of a dark image stays below MIN_GAIN.
MAX_RATIO = 0.4
MIN_GAIN = 8


def unshifted_rows(left_eye: np.ndarray, before: np.ndarray | None) -> np.ndarray | None:
    """A sample of the last rows of ``left_eye``, one channel of an image. None where they are shifted against
    ``before``, the result of this function for the frame before.

    With None for ``before`` there is no check, so the check never finds two frames in a row.
    """
    rows = left_eye[-LAST_ROWS::ROW_STEP, ::COLUMN_STEP].astype(np.int16)
    if before is None:
        return rows
    for shift in range(BLOCK_PX // COLUMN_STEP, rows.shape[1], BLOCK_PX // COLUMN_STEP):
        first, last = slice(None, -shift), slice(shift, None)
        for kept, source in ((first, last), (last, first)):
            in_place = np.abs(rows[:, kept] - before[:, kept]).mean()
            shifted = np.abs(rows[:, kept] - before[:, source]).mean()
            if shifted < MAX_RATIO * in_place and in_place - shifted > MIN_GAIN:
                return None
    return rows
